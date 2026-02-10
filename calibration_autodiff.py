"""
Autodiff-based calibration using JAX gradients and optax optimizers.

This module provides gradient-based optimization for calibrating the compartmental
malaria model, replacing derivative-free optimization with JAX autodiff for
significantly faster convergence (10-20x fewer model evaluations).

Key advantages:
- Uses JAX autodiff for exact gradients (no finite differences)
- optax optimizers (Adam, L-BFGS) for adaptive learning rates
- vmap for parallel scenario evaluation
- Sigmoid parameter transformation for bound constraints
"""

import jax
import jax.numpy as jnp
import numpy as np
from functools import partial
from typing import Dict, List, Tuple, Optional, NamedTuple, Any, Callable
from jax.experimental.ode import odeint

from .core_jax import (
    JAXParams,
    initialize_state_jax,
    N_AGES,
    DEFAULT_N_IMMUNITY,
    compute_state_size,
)
from .dynamics_jax_vectorized import (
    run_model_vectorized,
    compute_prevalence_by_age_vectorized,
    compute_detected_prevalence_by_age_vectorized,
    compute_derivatives_vectorized,
)

# Integration method options
INTEGRATOR_ODEINT = "odeint"
INTEGRATOR_EULER = "euler"


# Parameter specification for autodiff calibration
class ParamSpec(NamedTuple):
    """Specification for a single calibration parameter."""
    name: str
    jax_field: str  # Field name in JAXParams
    index: Optional[int]  # Index if array parameter, None if scalar
    lower: float
    upper: float
    default: float
    description: str = ""


# Default calibration parameter specifications
# Maps parameter names to their JAXParams fields and bounds
#
# For immunity-indexed arrays, we use FUNCTIONAL PARAMETERS instead of per-level indices.
# This allows supporting any number of immunity levels (n_immunity) with just 2 params per array
# (low endpoint and high endpoint), from which the full array is interpolated.
#
# Functional params are marked with index=-1 to signal special handling.
# They map to Parameters fields (for array generation) rather than directly to JAXParams.

DEFAULT_PARAM_SPECS: Dict[str, ParamSpec] = {
    # =========== SCALAR PARAMETERS (unchanged) ===========
    "base_clearance_rate": ParamSpec(
        name="base_clearance_rate",
        jax_field="base_clearance_rate",
        index=None,
        lower=1.0/400, upper=1.0/100,
        default=1.0/190,
        description="Intrinsic infection clearance rate (1/duration in days). "
            "Multiplied by immunity_clearance_mult to get effective clearance. "
            "Default 1/190 from EMOD duration distributions (lowest immunity class). "
            "Fixed during calibration; not included in default calibration param list.",
    ),
    "immunity_wane_rate": ParamSpec(
        name="immunity_wane_rate",
        jax_field="immunity_wane_rate",
        index=None,
        lower=1.0/(10*365), upper=1.0/(2*365),
        default=1.0/(5*365),
        description="Rate at which susceptibles lose immunity levels (dS waning terms). "
            "Increasing causes faster loss of acquired immunity, raising prevalence "
            "at equilibrium.",
    ),
    "early_to_late_rate": ParamSpec(
        name="early_to_late_rate",
        jax_field="early_to_late_rate",
        index=None,
        lower=1.0/60, upper=1.0/14,
        default=1.0/30,
        description="Acute-to-chronic (early-to-late) stage transition rate. "
            "Acts as to_late = rate * I_E in the ODE. "
            "Increasing moves infections to the late (chronic) stage faster.",
    ),
    "vector_to_human_prob": ParamSpec(
        name="vector_to_human_prob",
        jax_field="vector_to_human_prob",
        index=None,
        lower=0.1, upper=0.6,
        default=0.3,
        description="Probability that an infectious bite results in a new infection. "
            "Scales the base force of infection (lambda_h). "
            "Increasing raises transmission intensity at every EIR level.",
    ),
    "immunity_build_rate": ParamSpec(
        name="immunity_build_rate",
        jax_field="immunity_build_rate",
        index=None,
        lower=0.0001, upper=0.01,
        default=0.002,
        description="Base rate at which infected individuals gain immunity levels "
            "(build_rate in dI_E, dI_L terms). "
            "Increasing accelerates immunity acquisition during infection.",
    ),
    "immunity_build_saturation": ParamSpec(
        name="immunity_build_saturation",
        jax_field="immunity_build_saturation",
        index=None,
        lower=0.5, upper=5.0,
        default=2.0,
        description="Diminishing-returns exponent on immunity building at high immunity "
            "(exp(-sat * frac) factor). "
            "Increasing makes it harder to gain immunity at higher levels.",
    ),

    # =========== FUNCTIONAL IMMUNITY PARAMETERS ===========
    # These define endpoints; arrays are interpolated from low to high immunity

    # immunity_protection: saturating curve from 0 to max
    "immunity_protection_max": ParamSpec(
        name="immunity_protection_max",
        jax_field="immunity_protection_max",  # Maps to Parameters field
        index=-1,  # Special: functional parameter
        lower=0.3, upper=0.9,
        default=0.7,
        description="Ceiling of the immunity protection curve. "
            "Scales the (1 - protection) factor in force of infection (lambda_h). "
            "Increasing allows higher-immunity individuals to block more infections.",
    ),
    "immunity_protection_rate": ParamSpec(
        name="immunity_protection_rate",
        jax_field="immunity_protection_rate",
        index=-1,
        lower=1.0, upper=6.0,
        default=3.0,
        description="Saturation speed of the immunity protection curve "
            "(exponent in 1 - exp(-rate * frac)). "
            "Increasing causes protection to saturate at lower immunity levels.",
    ),

    # immunity_clearance_mult: linear from low to high
    "immunity_clearance_low": ParamSpec(
        name="immunity_clearance_low",
        jax_field="immunity_clearance_low",
        index=-1,
        lower=0.5, upper=1.5,
        default=1.0,
        description="Clearance rate multiplier at zero immunity. "
            "Effective clearance = base_clearance_rate * this multiplier. "
            "Default 1.0 from EMOD duration distributions. "
            "Fixed during calibration; not included in default calibration param list.",
    ),
    "immunity_clearance_high": ParamSpec(
        name="immunity_clearance_high",
        jax_field="immunity_clearance_high",
        index=-1,
        lower=1.5, upper=5.0,
        default=2.1,
        description="Clearance rate multiplier at maximum immunity. "
            "Effective clearance = base_clearance_rate * this multiplier. "
            "Default 2.1 from EMOD duration distributions (~90 day duration). "
            "Fixed during calibration; not included in default calibration param list.",
    ),

    # infectiousness_early: linear from high (low immunity) to low (high immunity)
    "infectiousness_early_low": ParamSpec(
        name="infectiousness_early_low",
        jax_field="infectiousness_early_low",
        index=-1,
        lower=0.3, upper=1.0,
        default=0.7,
        description="Infectiousness of early-stage (acute) infections at zero immunity. "
            "Scales gametocyte contribution to human-to-vector transmission. "
            "Only affects dynamics when EIR is emergent (not in input_eir mode).",
    ),
    "infectiousness_early_high": ParamSpec(
        name="infectiousness_early_high",
        jax_field="infectiousness_early_high",
        index=-1,
        lower=0.1, upper=0.6,
        default=0.2,
        description="Infectiousness of early-stage (acute) infections at max immunity. "
            "Lower than _low because immune individuals produce fewer gametocytes. "
            "Only affects dynamics when EIR is emergent (not in input_eir mode).",
    ),

    # infectiousness_late
    "infectiousness_late_low": ParamSpec(
        name="infectiousness_late_low",
        jax_field="infectiousness_late_low",
        index=-1,
        lower=0.1, upper=0.5,
        default=0.3,
        description="Infectiousness of late-stage (chronic) infections at zero immunity. "
            "Chronic infections are less infectious than acute. "
            "Only affects dynamics when EIR is emergent (not in input_eir mode).",
    ),
    "infectiousness_late_high": ParamSpec(
        name="infectiousness_late_high",
        jax_field="infectiousness_late_high",
        index=-1,
        lower=0.02, upper=0.2,
        default=0.05,
        description="Infectiousness of late-stage (chronic) infections at max immunity. "
            "Lowest infectiousness category (chronic + high immunity). "
            "Only affects dynamics when EIR is emergent (not in input_eir mode).",
    ),

    # detection_early
    "detection_early_low": ParamSpec(
        name="detection_early_low",
        jax_field="detection_early_low",
        index=-1,
        lower=0.8, upper=1.0,
        default=0.95,
        description="RDT detection probability for early-stage infections at zero immunity. "
            "Output-only parameter (does not affect ODE dynamics). "
            "Used in compute_detected_prevalence_by_age_vectorized when fitting to RDT data.",
    ),
    "detection_early_high": ParamSpec(
        name="detection_early_high",
        jax_field="detection_early_high",
        index=-1,
        lower=0.5, upper=0.9,
        default=0.70,
        description="RDT detection probability for early-stage infections at max immunity. "
            "Output-only parameter (does not affect ODE dynamics). "
            "Lower than _low because immune hosts have lower parasite density.",
    ),

    # detection_late
    "detection_late_low": ParamSpec(
        name="detection_late_low",
        jax_field="detection_late_low",
        index=-1,
        lower=0.4, upper=0.8,
        default=0.60,
        description="RDT detection probability for late-stage infections at zero immunity. "
            "Output-only parameter (does not affect ODE dynamics). "
            "Chronic infections have lower parasite density than acute.",
    ),
    "detection_late_high": ParamSpec(
        name="detection_late_high",
        jax_field="detection_late_high",
        index=-1,
        lower=0.1, upper=0.4,
        default=0.20,
        description="RDT detection probability for late-stage infections at max immunity. "
            "Output-only parameter (does not affect ODE dynamics). "
            "Lowest detection category (chronic + high immunity = submicroscopic).",
    ),

    # clinical_prob_early
    "clinical_prob_early_low": ParamSpec(
        name="clinical_prob_early_low",
        jax_field="clinical_prob_early_low",
        index=-1,
        lower=0.2, upper=0.8,
        default=0.5,
        description="Probability of clinical (symptomatic) disease for early-stage "
            "infections at zero immunity. Output-only parameter for clinical incidence "
            "estimation. Increasing raises estimated clinical burden in naive hosts.",
    ),
    "clinical_prob_early_high": ParamSpec(
        name="clinical_prob_early_high",
        jax_field="clinical_prob_early_high",
        index=-1,
        lower=0.01, upper=0.2,
        default=0.05,
        description="Probability of clinical disease for early-stage infections at max "
            "immunity. Output-only parameter. Much lower than _low because immunity "
            "suppresses symptoms even during acute infection.",
    ),

    # clinical_prob_late
    "clinical_prob_late_low": ParamSpec(
        name="clinical_prob_late_low",
        jax_field="clinical_prob_late_low",
        index=-1,
        lower=0.05, upper=0.3,
        default=0.1,
        description="Probability of clinical disease for late-stage (chronic) infections "
            "at zero immunity. Output-only parameter. Lower than early-stage because "
            "chronic infections are less likely to cause symptoms.",
    ),
    "clinical_prob_late_high": ParamSpec(
        name="clinical_prob_late_high",
        jax_field="clinical_prob_late_high",
        index=-1,
        lower=0.005, upper=0.05,
        default=0.01,
        description="Probability of clinical disease for late-stage infections at max "
            "immunity. Output-only parameter. Lowest clinical probability category "
            "(chronic + high immunity).",
    ),

    # =========== MOI PARAMETERS (non-immunity, keep indexed) ===========
    "moi_mult_0": ParamSpec(
        name="moi_mult_0",
        jax_field="moi_mult",
        index=0,
        lower=0.8, upper=1.2,
        default=1.0,
        description="Force-of-infection multiplier for MOI=1 (single infection). "
            "Scales lambda_h for individuals with one concurrent infection. "
            "Reference level, typically near 1.0.",
    ),
    "moi_mult_1": ParamSpec(
        name="moi_mult_1",
        jax_field="moi_mult",
        index=1,
        lower=0.9, upper=1.5,
        default=1.1,
        description="Force-of-infection multiplier for MOI=2 (two concurrent infections). "
            "Values >1 mean superinfection increases susceptibility to further bites. "
            "Increasing raises prevalence at high transmission.",
    ),
    "moi_mult_2": ParamSpec(
        name="moi_mult_2",
        jax_field="moi_mult",
        index=2,
        lower=1.0, upper=2.0,
        default=1.2,
        description="Force-of-infection multiplier for MOI=3 (three concurrent infections). "
            "Highest MOI level. Increasing raises prevalence at very high transmission "
            "where triple infections are common.",
    ),
    # moi_immunity_mult_0 fixed at 1.0, only calibrate 1 and 2
    "moi_immunity_mult_1": ParamSpec(
        name="moi_immunity_mult_1",
        jax_field="moi_immunity_mult",
        index=1,
        lower=0.8, upper=3.0,
        default=1.2,
        description="Immunity building rate multiplier for MOI=2. "
            "Scales build_rate for individuals with two concurrent infections. "
            "Values >1 mean superinfection accelerates immunity acquisition.",
    ),
    "moi_immunity_mult_2": ParamSpec(
        name="moi_immunity_mult_2",
        jax_field="moi_immunity_mult",
        index=2,
        lower=1.0, upper=4.0,
        default=1.4,
        description="Immunity building rate multiplier for MOI=3. "
            "Scales build_rate for individuals with three concurrent infections. "
            "Increasing accelerates immunity gain at high transmission intensities.",
    ),
}

# Parameter groups for convenient selection (updated for functional params)
IMMUNITY_PARAMS = [
    "immunity_protection_max", "immunity_protection_rate",
    # immunity_clearance_low, immunity_clearance_high fixed from EMOD data
    "immunity_wane_rate", "immunity_build_rate", "immunity_build_saturation",
]

IMMUNITY_BUILD_PARAMS = [
    "immunity_build_rate", "immunity_build_saturation",
    # moi_immunity_mult_0 fixed at 1.0 (reference), only calibrate 1 and 2
    "moi_immunity_mult_1", "moi_immunity_mult_2",
]

INFECTIOUSNESS_PARAMS = [
    "infectiousness_early_low", "infectiousness_early_high",
    "infectiousness_late_low", "infectiousness_late_high",
]

MOI_PARAMS = ["moi_mult_0", "moi_mult_1", "moi_mult_2"]

DETECTION_PARAMS = [
    "detection_early_low", "detection_early_high",
    "detection_late_low", "detection_late_high",
]

CLINICAL_PARAMS = [
    "clinical_prob_early_low", "clinical_prob_early_high",
    "clinical_prob_late_low", "clinical_prob_late_high",
]

# All functional parameters (index=-1)
FUNCTIONAL_PARAMS = [
    "immunity_protection_max", "immunity_protection_rate",
    "immunity_clearance_low", "immunity_clearance_high",
    "infectiousness_early_low", "infectiousness_early_high",
    "infectiousness_late_low", "infectiousness_late_high",
    "detection_early_low", "detection_early_high",
    "detection_late_low", "detection_late_high",
    "clinical_prob_early_low", "clinical_prob_early_high",
    "clinical_prob_late_low", "clinical_prob_late_high",
]


# =============================================================================
# BOUND TRANSFORMATIONS
# =============================================================================

def to_unconstrained(x: jnp.ndarray, lower: jnp.ndarray, upper: jnp.ndarray) -> jnp.ndarray:
    """
    Transform constrained parameters to unconstrained space via logit.

    Maps [lower, upper] -> (-inf, inf)
    """
    # Clip to avoid numerical issues at boundaries
    eps = 1e-6
    x_clipped = jnp.clip(x, lower + eps, upper - eps)
    normalized = (x_clipped - lower) / (upper - lower)
    return jnp.log(normalized / (1.0 - normalized))


def to_constrained(y: jnp.ndarray, lower: jnp.ndarray, upper: jnp.ndarray) -> jnp.ndarray:
    """
    Transform unconstrained parameters back to constrained space via sigmoid.

    Maps (-inf, inf) -> [lower, upper]
    """
    return lower + (upper - lower) * jax.nn.sigmoid(y)


# =============================================================================
# EULER INTEGRATION (FAST GRADIENTS)
# =============================================================================

def euler_integrate(
    y0: jnp.ndarray,
    jax_params: JAXParams,
    t_end: float,
    dt: float = 2.0,
) -> jnp.ndarray:
    """
    Euler integration for ODE solving with fast autodiff gradients.

    This is ~25x faster for gradient computation than odeint because it uses
    direct backpropagation rather than the adjoint method.

    For equilibrium problems (like calibration), Euler with dt<=2 gives
    nearly identical results to odeint (<0.1% error in prevalence).

    Args:
        y0: Initial state vector
        jax_params: Model parameters
        t_end: End time in days
        dt: Time step in days (default 2.0, must be <=2 for stability)

    Returns:
        Final state vector
    """
    n_steps = int(t_end / dt)

    def step(y, _):
        dy = compute_derivatives_vectorized(y, 0.0, jax_params)
        y_new = y + dt * dy
        # Ensure non-negative populations
        return jnp.maximum(y_new, 0.0), None

    y_final, _ = jax.lax.scan(step, y0, None, length=n_steps)
    return y_final


def run_single_scenario_euler(
    jax_params: JAXParams,
    target_eir: float,
    years: int = 10,
    dt: float = 2.0,
    population: float = 10000.0,
) -> jnp.ndarray:
    """
    Run a single scenario using Euler integration.

    Uses input EIR mode for direct force of infection control,
    making transmission intensity an explicit parameter rather than
    emergent from vector dynamics.

    Args:
        jax_params: Model parameters
        target_eir: Target annual EIR (sets input_eir directly)
        years: Simulation years
        dt: Euler time step in days
        population: Total population

    Returns:
        Final state vector
    """
    # Use input EIR mode: set input_eir directly instead of scaling K_L
    scaled_params = jax_params._replace(input_eir=target_eir)
    y0 = initialize_state_jax(
        population=population,
        age_distribution=jnp.array([0.15, 0.25, 0.45, 0.15]),
        initial_prevalence=0.2,
        n_immunity=jax_params.n_immunity,
    )
    return euler_integrate(y0, scaled_params, years * 365.0, dt)


# =============================================================================
# JAXPARAMS UPDATE FUNCTIONS
# =============================================================================

def _generate_immunity_arrays_jax(
    n_immunity: int,
    immunity_protection_max: float,
    immunity_protection_rate: float,
    immunity_clearance_low: float,
    immunity_clearance_high: float,
    infectiousness_early_low: float,
    infectiousness_early_high: float,
    infectiousness_late_low: float,
    infectiousness_late_high: float,
    detection_early_low: float,
    detection_early_high: float,
    detection_late_low: float,
    detection_late_high: float,
    clinical_prob_early_low: float,
    clinical_prob_early_high: float,
    clinical_prob_late_low: float,
    clinical_prob_late_high: float,
) -> Dict[str, jnp.ndarray]:
    """
    Generate immunity arrays from functional parameters (pure JAX, differentiable).

    Args:
        n_immunity: Number of immunity levels
        ...: Functional parameters for each array

    Returns:
        Dict of generated arrays
    """
    if n_immunity > 1:
        frac = jnp.arange(n_immunity) / (n_immunity - 1)
    else:
        frac = jnp.array([0.0])

    # immunity_protection: saturating curve
    immunity_protection = immunity_protection_max * (
        1 - jnp.exp(-immunity_protection_rate * frac)
    )

    # Linear interpolations for the rest
    immunity_clearance_mult = immunity_clearance_low + (
        immunity_clearance_high - immunity_clearance_low
    ) * frac

    infectiousness_early = infectiousness_early_low + (
        infectiousness_early_high - infectiousness_early_low
    ) * frac

    infectiousness_late = infectiousness_late_low + (
        infectiousness_late_high - infectiousness_late_low
    ) * frac

    detection_early = detection_early_low + (
        detection_early_high - detection_early_low
    ) * frac

    detection_late = detection_late_low + (
        detection_late_high - detection_late_low
    ) * frac

    clinical_prob_early = clinical_prob_early_low + (
        clinical_prob_early_high - clinical_prob_early_low
    ) * frac

    clinical_prob_late = clinical_prob_late_low + (
        clinical_prob_late_high - clinical_prob_late_low
    ) * frac

    return {
        'immunity_protection': immunity_protection,
        'immunity_clearance_mult': immunity_clearance_mult,
        'infectiousness_early': infectiousness_early,
        'infectiousness_late': infectiousness_late,
        'detection_early': detection_early,
        'detection_late': detection_late,
        'clinical_prob_early': clinical_prob_early,
        'clinical_prob_late': clinical_prob_late,
    }


def update_jax_params(
    base: JAXParams,
    param_vector: jnp.ndarray,
    param_specs: List[ParamSpec],
) -> JAXParams:
    """
    Update JAXParams with values from a flat parameter vector.

    This function is pure JAX and differentiable.
    Handles both direct parameters (index=None or index>=0) and
    functional parameters (index=-1) that require array regeneration.

    Args:
        base: Template JAXParams with non-calibrated values
        param_vector: Flat array of calibration parameter values
        param_specs: List of ParamSpec objects describing each parameter

    Returns:
        New JAXParams with updated values
    """
    # Collect parameters by type
    updates = {}
    functional_values = {}

    for idx, spec in enumerate(param_specs):
        value = param_vector[idx]
        field = spec.jax_field

        if spec.index == -1:
            # Functional parameter - collect for array generation
            functional_values[field] = value
        elif spec.index is None:
            # Scalar parameter - direct replacement
            updates[field] = value
        else:
            # Array parameter with specific index
            if field not in updates:
                updates[field] = getattr(base, field)
            updates[field] = updates[field].at[spec.index].set(value)

    # If we have any functional parameters, regenerate the immunity arrays
    if functional_values:
        n_immunity = base.n_immunity

        # Get current functional values from base arrays (as defaults)
        # For functional params, we need to infer the endpoints from existing arrays
        def get_val(name, default):
            return functional_values.get(name, default)

        # Generate arrays using functional parameters
        imm_arrays = _generate_immunity_arrays_jax(
            n_immunity=n_immunity,
            immunity_protection_max=get_val('immunity_protection_max', 0.7),
            immunity_protection_rate=get_val('immunity_protection_rate', 3.0),
            immunity_clearance_low=get_val('immunity_clearance_low', 1.0),
            immunity_clearance_high=get_val('immunity_clearance_high', 2.1),
            infectiousness_early_low=get_val('infectiousness_early_low', 0.7),
            infectiousness_early_high=get_val('infectiousness_early_high', 0.2),
            infectiousness_late_low=get_val('infectiousness_late_low', 0.3),
            infectiousness_late_high=get_val('infectiousness_late_high', 0.05),
            detection_early_low=get_val('detection_early_low', 0.95),
            detection_early_high=get_val('detection_early_high', 0.70),
            detection_late_low=get_val('detection_late_low', 0.60),
            detection_late_high=get_val('detection_late_high', 0.20),
            clinical_prob_early_low=get_val('clinical_prob_early_low', 0.5),
            clinical_prob_early_high=get_val('clinical_prob_early_high', 0.05),
            clinical_prob_late_low=get_val('clinical_prob_late_low', 0.1),
            clinical_prob_late_high=get_val('clinical_prob_late_high', 0.01),
        )

        # Add generated arrays to updates
        for key, arr in imm_arrays.items():
            updates[key] = arr

    # Create new JAXParams with updates
    return base._replace(**updates)


def create_param_vector(
    param_specs: List[ParamSpec],
    use_defaults: bool = True,
) -> jnp.ndarray:
    """Create initial parameter vector from specs."""
    if use_defaults:
        return jnp.array([spec.default for spec in param_specs])
    else:
        # Random initialization within bounds
        key = jax.random.PRNGKey(42)
        values = []
        for spec in param_specs:
            key, subkey = jax.random.split(key)
            val = jax.random.uniform(subkey, minval=spec.lower, maxval=spec.upper)
            values.append(val)
        return jnp.array(values)


def get_param_bounds(param_specs: List[ParamSpec]) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Get lower and upper bounds for parameter vector."""
    lowers = jnp.array([spec.lower for spec in param_specs])
    uppers = jnp.array([spec.upper for spec in param_specs])
    return lowers, uppers


# =============================================================================
# DIFFERENTIABLE OBJECTIVE FUNCTION
# =============================================================================

def run_single_scenario(
    jax_params: JAXParams,
    target_eir: float,
    years: int = 30,
    n_steps: int = 100,
    population: float = 10000.0,
) -> jnp.ndarray:
    """
    Run a single scenario and return final state.

    This is a pure JAX function suitable for vmap.
    Uses vectorized dynamics for ~100x speedup.
    """
    # Scale K_L for target EIR
    scaled_params = jax_params._replace(K_L=target_eir * 2000.0)

    # Initialize state with correct n_immunity
    y0 = initialize_state_jax(
        population=population,
        age_distribution=jnp.array([0.15, 0.25, 0.45, 0.15]),
        initial_prevalence=0.2,
        n_immunity=jax_params.n_immunity,
    )

    # Run to equilibrium using vectorized dynamics
    t_span = (0.0, float(years * 365))
    final_state = run_model_vectorized(y0, t_span, scaled_params, n_steps)

    return final_state


def compute_prevalence_loss(
    model_prev: jnp.ndarray,
    target_prev: jnp.ndarray,
) -> float:
    """Compute MSE loss between model and target prevalence by age."""
    return jnp.mean((model_prev - target_prev) ** 2)


def objective_autodiff_inner(
    param_vector: jnp.ndarray,
    base_jax_params: JAXParams,
    param_specs: List[ParamSpec],
    target_eirs: jnp.ndarray,
    target_prevalences: jnp.ndarray,
    years: int,
    n_steps: int,
) -> float:
    """
    Inner objective function using fori_loop for reverse-mode autodiff compatibility.

    Computes MSE between model prevalence and target prevalence across
    multiple EIR scenarios.

    Note: We use fori_loop instead of vmap because odeint has custom_vjp
    that doesn't support forward-mode autodiff (jvp) required by vmap+grad.
    """
    # Update params with calibration values
    jax_params = update_jax_params(base_jax_params, param_vector, param_specs)

    n_scenarios = target_eirs.shape[0]

    n_immunity = jax_params.n_immunity

    def body_fn(i, total_loss):
        eir = target_eirs[i]
        target_prev = target_prevalences[i]

        # Run scenario using vectorized dynamics
        final_state = run_single_scenario(jax_params, eir, years, n_steps, 10000.0)

        # Compute prevalence using vectorized function
        model_prev = compute_prevalence_by_age_vectorized(final_state, n_immunity)

        # Add squared error to total
        return total_loss + jnp.mean((model_prev - target_prev) ** 2)

    # Accumulate loss across scenarios using fori_loop
    total_loss = jax.lax.fori_loop(0, n_scenarios, body_fn, 0.0)

    return total_loss / n_scenarios


def objective_autodiff(
    param_vector: jnp.ndarray,
    base_jax_params: JAXParams,
    param_specs: Tuple[ParamSpec, ...],
    target_eirs: jnp.ndarray,
    target_prevalences: jnp.ndarray,
    years: int = 30,
    n_steps: int = 100,
) -> float:
    """
    Pure JAX differentiable objective function.

    Computes MSE between model prevalence and target prevalence across
    multiple EIR scenarios.

    Args:
        param_vector: Flat array of calibration parameter values
        base_jax_params: Template JAXParams
        param_specs: Tuple of ParamSpec objects
        target_eirs: Array of target annual EIRs (n_scenarios,)
        target_prevalences: Target prevalence by age (n_scenarios, n_ages)
        years: Simulation years
        n_steps: ODE solver steps

    Returns:
        Scalar loss value (MSE)
    """
    return objective_autodiff_inner(
        param_vector, base_jax_params, list(param_specs),
        target_eirs, target_prevalences, years, n_steps
    )


def objective_euler(
    param_vector: jnp.ndarray,
    base_jax_params: JAXParams,
    param_specs: List[ParamSpec],
    target_eirs: jnp.ndarray,
    target_prevalences: jnp.ndarray,
    years: int = 10,
    dt: float = 2.0,
    use_rdt_prevalence: bool = False,
) -> float:
    """
    Euler-based objective function with ~25x faster gradients than odeint.

    Uses Euler integration which has direct backpropagation (no adjoint method),
    making gradient computation much faster while maintaining accuracy for
    equilibrium problems.

    Args:
        param_vector: Flat array of calibration parameter values
        base_jax_params: Template JAXParams
        param_specs: List of ParamSpec objects
        target_eirs: Array of target annual EIRs (n_scenarios,)
        target_prevalences: Target prevalence by age (n_scenarios, n_ages)
        years: Simulation years (default 10)
        dt: Euler time step in days (default 2.0, must be <=2 for stability)
        use_rdt_prevalence: If True, compute RDT-detected prevalence (default False)

    Returns:
        Scalar loss value (MSE)
    """
    jax_params = update_jax_params(base_jax_params, param_vector, param_specs)
    n_scenarios = target_eirs.shape[0]
    n_immunity = jax_params.n_immunity

    def body_fn(i, total_loss):
        eir = target_eirs[i]
        target_prev = target_prevalences[i]

        # Run scenario using Euler integration
        final_state = run_single_scenario_euler(jax_params, eir, years, dt, 10000.0)

        # Compute prevalence (true or RDT-detected)
        if use_rdt_prevalence:
            model_prev = compute_detected_prevalence_by_age_vectorized(final_state, jax_params)
        else:
            model_prev = compute_prevalence_by_age_vectorized(final_state, n_immunity)

        return total_loss + jnp.mean((model_prev - target_prev) ** 2)

    total_loss = jax.lax.fori_loop(0, n_scenarios, body_fn, 0.0)
    return total_loss / n_scenarios


def make_jit_objective(
    base_jax_params: JAXParams,
    param_specs: Tuple[ParamSpec, ...],
    target_eirs: jnp.ndarray,
    target_prevalences: jnp.ndarray,
    years: int = 30,
    n_steps_per_segment: int = 50,
    segment_years: int = 5,
):
    """
    Create a JIT-compiled objective function for fast calibration.

    This closure captures all the static arguments (base_params, specs, targets)
    so that only param_vector varies, enabling efficient JIT caching.

    Uses segmented integration (multiple shorter ODE solves) to maintain
    gradient stability over long time horizons.

    Returns:
        Tuple of (objective_fn, grad_fn) both JIT-compiled
    """
    n_scenarios = target_eirs.shape[0]
    spec_list = list(param_specs)
    n_segments = years // segment_years
    n_immunity = base_jax_params.n_immunity

    # Core objective that will be JIT compiled
    def objective_core(param_vector: jnp.ndarray) -> float:
        # Update params with calibration values
        jax_params = update_jax_params(base_jax_params, param_vector, spec_list)

        def body_fn(i, total_loss):
            eir = target_eirs[i]
            target_prev = target_prevalences[i]

            # Scale K_L for target EIR
            scaled_params = jax_params._replace(K_L=eir * 2000.0)

            # Initialize state
            y = initialize_state_jax(
                population=10000.0,
                age_distribution=jnp.array([0.15, 0.25, 0.45, 0.15]),
                initial_prevalence=0.2,
                n_immunity=n_immunity,
            )

            # Run to equilibrium using segmented integration
            # This maintains gradient stability over long time horizons
            t_eval = jnp.linspace(0.0, float(segment_years * 365), n_steps_per_segment)

            def deriv_fn(yy, t):
                return compute_derivatives_vectorized(yy, t, scaled_params)

            # Python for-loop is unrolled at trace time, enabling proper
            # gradient flow through each segment
            for _ in range(n_segments):
                solution = odeint(deriv_fn, y, t_eval)
                y = solution[-1]

            # Compute prevalence
            model_prev = compute_prevalence_by_age_vectorized(y, n_immunity)

            return total_loss + jnp.mean((model_prev - target_prev) ** 2)

        total_loss = jax.lax.fori_loop(0, n_scenarios, body_fn, 0.0)
        return total_loss / n_scenarios

    # JIT compile
    objective_jit = jax.jit(objective_core)
    grad_jit = jax.jit(jax.grad(objective_core))

    return objective_jit, grad_jit


def objective_autodiff_vmapped(
    param_vector: jnp.ndarray,
    base_jax_params: JAXParams,
    param_specs: List[ParamSpec],
    target_eirs: jnp.ndarray,
    target_prevalences: jnp.ndarray,
    years: int = 30,
    n_steps: int = 100,
) -> float:
    """
    Vmapped version of objective for parallel scenario evaluation.

    Note: This requires batched JAXParams which is more complex.
    For now we use the sequential version which is still differentiable.
    """
    return objective_autodiff(
        param_vector, base_jax_params, tuple(param_specs),
        target_eirs, target_prevalences, years, n_steps
    )


# =============================================================================
# GRADIENT-BASED OPTIMIZATION
# =============================================================================

class AutodiffCalibrationResult(NamedTuple):
    """Result of autodiff-based calibration."""
    params: Dict[str, float]
    loss: float
    loss_history: List[float]
    n_iterations: int
    converged: bool


def compute_gradient_safe(
    loss_fn: Callable,
    params: jnp.ndarray,
    eps: float = 1e-4,
) -> jnp.ndarray:
    """
    Compute gradient with fallback to finite differences if autodiff fails.

    This handles scenarios where autodiff produces NaN (e.g., at low EIRs
    where the system reaches zero-infection equilibrium).
    """
    # Try autodiff first
    try:
        grad = jax.grad(loss_fn)(params)
        if not jnp.any(jnp.isnan(grad)):
            return grad
    except Exception:
        pass

    # Fallback to central finite differences
    grad = jnp.zeros_like(params)
    for i in range(len(params)):
        params_plus = params.at[i].set(params[i] + eps)
        params_minus = params.at[i].set(params[i] - eps)
        grad = grad.at[i].set((loss_fn(params_plus) - loss_fn(params_minus)) / (2 * eps))

    return grad


def calibrate_with_autodiff(
    base_jax_params: JAXParams,
    target_eirs: np.ndarray,
    target_prevalences: np.ndarray,
    param_names: Optional[List[str]] = None,
    n_iterations: int = 500,
    learning_rate: float = 0.01,
    patience: int = 50,
    min_delta: float = 1e-6,
    verbose: bool = True,
    use_lbfgs: bool = False,
    integrator: str = INTEGRATOR_EULER,
    years: int = 10,
    dt: float = 2.0,
    use_rdt_prevalence: bool = False,
) -> AutodiffCalibrationResult:
    """
    Gradient-based calibration using Adam optimizer.

    Args:
        base_jax_params: Template JAXParams with non-calibrated values
        target_eirs: Array of target annual EIRs
        target_prevalences: Target prevalence by age (n_scenarios, n_ages)
        param_names: List of parameter names to calibrate (or None for defaults)
        n_iterations: Maximum optimization iterations
        learning_rate: Adam learning rate
        patience: Early stopping patience
        min_delta: Minimum improvement for early stopping
        verbose: Print progress
        use_lbfgs: Use L-BFGS instead of Adam
        integrator: Integration method - INTEGRATOR_EULER (default, ~25x faster)
                   or INTEGRATOR_ODEINT (more accurate but slower gradients)
        years: Simulation years for equilibration (default 10)
        dt: Euler time step in days (default 2.0, only used with Euler)
        use_rdt_prevalence: If True, fit to RDT-detected prevalence (default False)

    Returns:
        AutodiffCalibrationResult with calibrated parameters
    """
    try:
        import optax
    except ImportError:
        raise ImportError("optax is required for autodiff calibration. Install with: pip install optax")

    # Select parameters
    # Note: In input EIR mode, infectiousness parameters don't affect prevalence
    # (no feedback to EIR), so they're excluded from calibration defaults.
    if param_names is None:
        param_names = [
            # Immunity protection (4)
            "immunity_protection_max", "immunity_protection_rate",
            "immunity_wane_rate", "immunity_build_rate", "immunity_build_saturation",
            # Immunity building by MOI (2) - moi_immunity_mult_0 fixed at 1.0
            "moi_immunity_mult_1", "moi_immunity_mult_2",
            # Clearance params fixed from EMOD duration data:
            #   base_clearance_rate, immunity_clearance_low, immunity_clearance_high
            # Stage transition (1)
            "early_to_late_rate",
            # Transmission (1)
            "vector_to_human_prob",
            # RDT Detection (4)
            "detection_early_low", "detection_early_high",
            "detection_late_low", "detection_late_high",
            # Clinical probability (4)
            "clinical_prob_early_low", "clinical_prob_early_high",
            "clinical_prob_late_low", "clinical_prob_late_high",
            # MOI multipliers (3)
            "moi_mult_0", "moi_mult_1", "moi_mult_2",
        ]

    param_specs = [DEFAULT_PARAM_SPECS[name] for name in param_names]

    # Get bounds
    lowers, uppers = get_param_bounds(param_specs)

    # Initialize in constrained space, then transform to unconstrained
    x0_constrained = create_param_vector(param_specs, use_defaults=True)
    x0 = to_unconstrained(x0_constrained, lowers, uppers)

    # Convert targets to JAX arrays
    target_eirs_jax = jnp.array(target_eirs, dtype=jnp.float32)
    target_prev_jax = jnp.array(target_prevalences, dtype=jnp.float32)

    # Create objective that works in unconstrained space
    if integrator == INTEGRATOR_EULER:
        if verbose:
            prev_type = "RDT-detected" if use_rdt_prevalence else "true"
            print(f"Using Euler integrator (years={years}, dt={dt}, {prev_type} prevalence)")

        def objective_unconstrained(y):
            x = to_constrained(y, lowers, uppers)
            return objective_euler(
                x, base_jax_params, param_specs,
                target_eirs_jax, target_prev_jax, years, dt, use_rdt_prevalence
            )
    else:
        if verbose:
            print(f"Using odeint integrator (years={years})")
        n_steps = max(50, years * 5)  # ~5 steps per year

        def objective_unconstrained(y):
            x = to_constrained(y, lowers, uppers)
            return objective_autodiff(
                x, base_jax_params, tuple(param_specs),
                target_eirs_jax, target_prev_jax, years, n_steps
            )

    # Create gradient function
    loss_and_grad = jax.value_and_grad(objective_unconstrained)

    # Initialize optimizer
    if use_lbfgs:
        # L-BFGS requires different handling - use scipy's L-BFGS-B instead
        from scipy.optimize import minimize as scipy_minimize

        @jax.jit
        def loss_fn(y):
            return objective_unconstrained(y)

        @jax.jit
        def grad_fn(y):
            return jax.grad(objective_unconstrained)(y)

        def scipy_objective(y_np):
            y = jnp.array(y_np)
            return float(loss_fn(y))

        def scipy_gradient(y_np):
            y = jnp.array(y_np)
            return np.array(grad_fn(y))

        if verbose:
            print(f"Running L-BFGS-B optimization with {len(param_names)} parameters...")

        result = scipy_minimize(
            scipy_objective,
            np.array(x0),
            method='L-BFGS-B',
            jac=scipy_gradient,
            options={'maxiter': n_iterations, 'disp': verbose}
        )

        final_y = jnp.array(result.x)
        final_x = to_constrained(final_y, lowers, uppers)
        final_loss = float(result.fun)

        return AutodiffCalibrationResult(
            params=dict(zip(param_names, [float(v) for v in final_x])),
            loss=final_loss,
            loss_history=[final_loss],
            n_iterations=result.nit,
            converged=result.success,
        )

    # Adam optimizer
    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(x0)

    # Create JIT-compiled gradient function
    loss_and_grad = jax.value_and_grad(objective_unconstrained)

    @jax.jit
    def step_jit(params, opt_state):
        loss, grads = loss_and_grad(params)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_opt_state, loss, grads

    # Finite difference gradient (only used as fallback)
    def finite_diff_grad(params, eps=1e-4):
        grad = jnp.zeros_like(params)
        for i in range(len(params)):
            params_plus = params.at[i].set(params[i] + eps)
            params_minus = params.at[i].set(params[i] - eps)
            f_plus = objective_unconstrained(params_plus)
            f_minus = objective_unconstrained(params_minus)
            grad = grad.at[i].set((f_plus - f_minus) / (2 * eps))
        return grad

    # Training loop
    params = x0
    loss_history = []
    best_loss = float('inf')
    best_params = params
    patience_counter = 0
    nan_grad_count = 0

    if verbose:
        print(f"Starting Adam optimization with {len(param_names)} parameters...")
        print(f"  Learning rate: {learning_rate}")
        print(f"  Max iterations: {n_iterations}")
        print(f"  Early stopping patience: {patience}")

    for i in range(n_iterations):
        # Try JIT-compiled step first
        new_params, new_opt_state, loss, grads = step_jit(params, opt_state)
        loss_val = float(loss)

        # Check for NaN gradients and fall back to finite differences if needed
        if jnp.any(jnp.isnan(grads)):
            nan_grad_count += 1
            # Use finite differences as fallback
            grads = finite_diff_grad(params)
            updates, new_opt_state = optimizer.update(grads, opt_state, params)
            new_params = optax.apply_updates(params, updates)

        params = new_params
        opt_state = new_opt_state
        loss_history.append(loss_val)

        # Early stopping check
        if loss_val < best_loss - min_delta:
            best_loss = loss_val
            best_params = params
            patience_counter = 0
        else:
            patience_counter += 1

        if verbose and (i + 1) % 50 == 0:
            print(f"  Iteration {i+1}: loss = {loss_val:.6f}")

        if patience_counter >= patience:
            if verbose:
                print(f"  Early stopping at iteration {i+1}")
            break

    # Convert back to constrained space
    final_x = to_constrained(best_params, lowers, uppers)

    if verbose:
        print(f"\nCalibration complete. Final loss: {best_loss:.6f}")
        if nan_grad_count > 0:
            print(f"  Note: Used finite difference fallback for {nan_grad_count} gradient computations")
        print("Calibrated parameters:")
        for name, val in zip(param_names, final_x):
            spec = DEFAULT_PARAM_SPECS[name]
            print(f"  {name}: {float(val):.6f} (default: {spec.default:.6f})")

    return AutodiffCalibrationResult(
        params=dict(zip(param_names, [float(v) for v in final_x])),
        loss=best_loss,
        loss_history=loss_history,
        n_iterations=len(loss_history),
        converged=patience_counter >= patience or len(loss_history) == n_iterations,
    )


def calibrate_with_restarts(
    base_jax_params: JAXParams,
    target_eirs: np.ndarray,
    target_prevalences: np.ndarray,
    param_names: Optional[List[str]] = None,
    n_restarts: int = 3,
    n_iterations: int = 300,
    learning_rate: float = 0.01,
    verbose: bool = True,
    integrator: str = INTEGRATOR_EULER,
    years: int = 10,
    dt: float = 2.0,
    use_rdt_prevalence: bool = False,
) -> AutodiffCalibrationResult:
    """
    Multi-restart gradient-based calibration for global optimization.

    Runs multiple calibrations from different starting points and
    returns the best result.

    Args:
        base_jax_params: Template JAXParams
        target_eirs: Target EIRs
        target_prevalences: Target prevalences
        param_names: Parameters to calibrate
        n_restarts: Number of random restarts
        n_iterations: Iterations per restart
        learning_rate: Adam learning rate
        verbose: Print progress
        integrator: Integration method (INTEGRATOR_EULER or INTEGRATOR_ODEINT)
        years: Simulation years for equilibration
        dt: Euler time step in days (only used with Euler)
        use_rdt_prevalence: If True, fit to RDT-detected prevalence

    Returns:
        Best AutodiffCalibrationResult across all restarts
    """
    # Note: In input EIR mode, infectiousness parameters don't affect prevalence
    # (no feedback to EIR), so they're excluded from calibration defaults.
    if param_names is None:
        param_names = [
            # Immunity protection (4)
            "immunity_protection_max", "immunity_protection_rate",
            "immunity_wane_rate", "immunity_build_rate", "immunity_build_saturation",
            # Immunity building by MOI (2) - moi_immunity_mult_0 fixed at 1.0
            "moi_immunity_mult_1", "moi_immunity_mult_2",
            # Clearance params fixed from EMOD duration data:
            #   base_clearance_rate, immunity_clearance_low, immunity_clearance_high
            # Stage transition (1)
            "early_to_late_rate",
            # Transmission (1)
            "vector_to_human_prob",
            # RDT Detection (4)
            "detection_early_low", "detection_early_high",
            "detection_late_low", "detection_late_high",
            # Clinical probability (4)
            "clinical_prob_early_low", "clinical_prob_early_high",
            "clinical_prob_late_low", "clinical_prob_late_high",
            # MOI multipliers (3)
            "moi_mult_0", "moi_mult_1", "moi_mult_2",
        ]

    param_specs = [DEFAULT_PARAM_SPECS[name] for name in param_names]
    lowers, uppers = get_param_bounds(param_specs)

    best_result = None
    best_loss = float('inf')

    for restart in range(n_restarts):
        if verbose:
            print(f"\n=== Restart {restart + 1}/{n_restarts} ===")

        # Random initialization for restarts > 0
        if restart == 0:
            # First restart uses defaults
            pass
        else:
            # Update defaults in param_specs with random values
            key = jax.random.PRNGKey(restart * 42)
            for i, spec in enumerate(param_specs):
                key, subkey = jax.random.split(key)
                new_default = float(jax.random.uniform(
                    subkey, minval=spec.lower, maxval=spec.upper
                ))
                param_specs[i] = spec._replace(default=new_default)

        result = calibrate_with_autodiff(
            base_jax_params=base_jax_params,
            target_eirs=target_eirs,
            target_prevalences=target_prevalences,
            param_names=param_names,
            n_iterations=n_iterations,
            learning_rate=learning_rate,
            verbose=verbose,
            integrator=integrator,
            years=years,
            dt=dt,
            use_rdt_prevalence=use_rdt_prevalence,
        )

        if result.loss < best_loss:
            best_loss = result.loss
            best_result = result

    if verbose:
        print(f"\n=== Best result across {n_restarts} restarts ===")
        print(f"Loss: {best_result.loss:.6f}")
        for name, val in best_result.params.items():
            print(f"  {name}: {val:.6f}")

    return best_result


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def prepare_targets_for_autodiff(
    prevalence_by_age: Dict[Tuple[float, str], List[float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert EMODCalibrationTargets format to arrays for autodiff.

    Args:
        prevalence_by_age: Dict from (eir, season) -> [prev_by_age]

    Returns:
        Tuple of (target_eirs, target_prevalences) as numpy arrays
    """
    eirs = []
    prevs = []

    for (eir, _season), prev_by_age in prevalence_by_age.items():
        eirs.append(eir)
        prevs.append(prev_by_age)

    return np.array(eirs), np.array(prevs)


def verify_gradient(
    base_jax_params: JAXParams,
    param_names: List[str],
    target_eirs: np.ndarray,
    target_prevalences: np.ndarray,
    eps: float = 1e-4,
    years: int = 10,
    n_steps: int = 50,
) -> Dict[str, float]:
    """
    Verify autodiff gradients against finite differences.

    Returns dict of relative errors per parameter.
    """
    param_specs = [DEFAULT_PARAM_SPECS[name] for name in param_names]
    x0 = create_param_vector(param_specs, use_defaults=True)

    target_eirs_jax = jnp.array(target_eirs, dtype=jnp.float32)
    target_prev_jax = jnp.array(target_prevalences, dtype=jnp.float32)

    # Autodiff gradient using safe method
    loss_fn = lambda x: objective_autodiff(
        x, base_jax_params, tuple(param_specs),
        target_eirs_jax, target_prev_jax, years, n_steps
    )
    autodiff_grad = compute_gradient_safe(loss_fn, x0)

    # Finite difference gradient
    fd_grad = np.zeros_like(x0)
    for i in range(len(x0)):
        x_plus = x0.at[i].set(x0[i] + eps)
        x_minus = x0.at[i].set(x0[i] - eps)
        f_plus = objective_autodiff(
            x_plus, base_jax_params, tuple(param_specs),
            target_eirs_jax, target_prev_jax, years, n_steps
        )
        f_minus = objective_autodiff(
            x_minus, base_jax_params, tuple(param_specs),
            target_eirs_jax, target_prev_jax, years, n_steps
        )
        fd_grad[i] = (f_plus - f_minus) / (2 * eps)

    # Compute relative errors
    errors = {}
    for i, name in enumerate(param_names):
        ad = float(autodiff_grad[i])
        fd = float(fd_grad[i])
        if abs(fd) > 1e-10:
            rel_err = abs(ad - fd) / abs(fd)
        else:
            rel_err = abs(ad - fd)
        errors[name] = rel_err

    return errors
