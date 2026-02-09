"""
Shared JAX infrastructure for compartmental malaria model.

Contains types, constants, index helpers, and initialization functions
used by both the active vectorized dynamics and the deprecated loop-based dynamics.

State vector layout (variable size based on n_immunity):
  - S[a,i]: Susceptible, indices 0 to N_AGES*n_immunity-1
  - I_Early[a,i,m]: Early-stage infected
  - I_Late[a,i,m]: Late-stage infected
  - V_L, V_S, V_E, V_I: Vector compartments (last 4)

For n_immunity=5 (default): 144 total compartments
For n_immunity=3 (legacy): 88 total compartments
"""

import jax
import jax.numpy as jnp
from typing import Tuple, NamedTuple

# Fixed constants
N_AGES = 4
N_MOI = 3
N_VECTOR = 4

# Default number of immunity levels (configurable via JAXParams)
DEFAULT_N_IMMUNITY = 5

# Legacy constants for backward compatibility (n_immunity=3)
N_IMMUNITY = 3  # Kept for imports, but JAXParams.n_immunity should be used
N_HUMAN = 84  # Legacy: 4 * 3 * (1 + 2*3) = 84
N_TOTAL = N_HUMAN + N_VECTOR  # Legacy: 88


def compute_state_size(n_immunity: int) -> int:
    """Compute total state vector size for given n_immunity."""
    n_human = N_AGES * n_immunity * (1 + 2 * N_MOI)
    return n_human + N_VECTOR


def get_vector_indices(n_immunity: int) -> Tuple[int, int, int, int]:
    """Get vector compartment indices for given n_immunity."""
    n_human = N_AGES * n_immunity * (1 + 2 * N_MOI)
    return n_human, n_human + 1, n_human + 2, n_human + 3


# Legacy vector indices (for n_immunity=3)
IDX_V_L = 84
IDX_V_S = 85
IDX_V_E = 86
IDX_V_I = 87


class JAXParams(NamedTuple):
    """
    Flattened parameter structure for JAX functions.

    All arrays must be JAX arrays for compatibility with JIT compilation.
    """
    # Intervention effects (scalars)
    a_eff: float  # Effective biting rate
    mu_v_eff: float  # Effective vector mortality
    treatment_mult: float
    vaccine_protect: float

    # Scalar parameters
    vector_to_human_prob: float
    larval_duration: float
    eip_days: float
    treatment_seeking_rate: float
    drug_efficacy: float
    early_to_late_rate: float
    base_clearance_rate: float
    immunity_wane_rate: float
    immunity_build_rate: float
    immunity_build_saturation: float  # Saturation rate (higher = slower building at high immunity)
    input_eir: float  # Annual input EIR (infectious bites/person/year), 0 = use vector dynamics
    birth_rate: float
    death_rate: float
    K_L: float

    # Number of immunity levels (no default - must be specified before arrays)
    n_immunity: int

    # Array parameters (must be jnp arrays)
    # Immunity-indexed arrays have shape (n_immunity,)
    immunity_protection: jnp.ndarray  # (n_immunity,)
    immunity_clearance_mult: jnp.ndarray  # (n_immunity,)
    infectiousness_early: jnp.ndarray  # (n_immunity,)
    infectiousness_late: jnp.ndarray  # (n_immunity,)
    moi_mult: jnp.ndarray  # (N_MOI,) = (3,)
    moi_immunity_mult: jnp.ndarray  # (N_MOI,) = (3,) MOI effect on immunity building
    clinical_prob_early: jnp.ndarray  # (n_immunity,)
    clinical_prob_late: jnp.ndarray  # (n_immunity,)
    detection_early: jnp.ndarray  # (n_immunity,) RDT detection by immunity level
    detection_late: jnp.ndarray  # (n_immunity,) RDT detection by immunity level
    age_death_mult: jnp.ndarray  # (N_AGES,) = (4,)
    age_clinical_mult: jnp.ndarray  # (N_AGES,) = (4,)
    age_widths: jnp.ndarray  # (N_AGES,) = (4,)
    age_biting_mult: jnp.ndarray  # (N_AGES,) = (4,) surface-area biting multiplier
    age_distribution: jnp.ndarray  # (N_AGES,) = (4,) fraction of population in each age group


def _idx_s(age: int, imm: int, n_immunity: int = N_IMMUNITY) -> int:
    """Index for susceptible compartment."""
    return age * n_immunity + imm


def _idx_i_early(age: int, imm: int, moi: int, n_immunity: int = N_IMMUNITY) -> int:
    """Index for early-stage infected compartment."""
    n_s = N_AGES * n_immunity
    return n_s + age * (n_immunity * N_MOI) + imm * N_MOI + moi


def _idx_i_late(age: int, imm: int, moi: int, n_immunity: int = N_IMMUNITY) -> int:
    """Index for late-stage infected compartment."""
    n_s = N_AGES * n_immunity
    n_ie = N_AGES * n_immunity * N_MOI
    return n_s + n_ie + age * (n_immunity * N_MOI) + imm * N_MOI + moi


def get_initial_immunity_distribution(n_immunity: int) -> jnp.ndarray:
    """
    Get initial immunity distribution (exponential decay favoring low immunity).

    Args:
        n_immunity: Number of immunity levels

    Returns:
        Array of length n_immunity with fractions summing to 1
    """
    weights = jnp.exp(-0.8 * jnp.arange(n_immunity))
    return weights / weights.sum()


def initialize_state_jax(
    population: float = 10000.0,
    age_distribution: jnp.ndarray = None,
    initial_prevalence: float = 0.1,
    n_immunity: int = DEFAULT_N_IMMUNITY,
) -> jnp.ndarray:
    """
    Initialize state vector for JAX model.

    Args:
        population: Total human population
        age_distribution: Fraction in each age group (4,)
        initial_prevalence: Initial infection prevalence
        n_immunity: Number of immunity levels

    Returns:
        Initial state vector (size depends on n_immunity)
    """
    if age_distribution is None:
        age_distribution = jnp.array([0.15, 0.25, 0.45, 0.15])

    # Compute state size and vector indices
    n_total = compute_state_size(n_immunity)
    idx_v_l, idx_v_s, idx_v_e, idx_v_i = get_vector_indices(n_immunity)

    y0 = jnp.zeros(n_total)

    # Get immunity distribution (exponential decay favoring low immunity)
    imm_fracs = get_initial_immunity_distribution(n_immunity)

    # Distribute human population
    for a in range(N_AGES):
        pop_a = population * age_distribution[a]

        for i in range(n_immunity):
            imm_frac = imm_fracs[i]
            pop_ai = pop_a * imm_frac

            # Susceptible vs infected
            s_pop = pop_ai * (1 - initial_prevalence)
            inf_pop = pop_ai * initial_prevalence

            y0 = y0.at[_idx_s(a, i, n_immunity)].set(s_pop)

            # Distribute infected across stages and MOI
            early_frac = 0.6
            late_frac = 0.4
            moi_fracs = [0.7, 0.2, 0.1]

            for m in range(N_MOI):
                y0 = y0.at[_idx_i_early(a, i, m, n_immunity)].set(inf_pop * early_frac * moi_fracs[m])
                y0 = y0.at[_idx_i_late(a, i, m, n_immunity)].set(inf_pop * late_frac * moi_fracs[m])

    # Initialize vectors
    target_vector_ratio = 2.0
    total_vectors = population * target_vector_ratio

    y0 = y0.at[idx_v_l].set(total_vectors * 0.3)
    y0 = y0.at[idx_v_s].set(total_vectors * 0.5)
    y0 = y0.at[idx_v_e].set(total_vectors * 0.1 * initial_prevalence)
    y0 = y0.at[idx_v_i].set(total_vectors * 0.1 * initial_prevalence)

    return y0


def compute_eir_jax(state: jnp.ndarray, biting_rate: float, n_immunity: int = N_IMMUNITY) -> float:
    """Compute EIR (infectious bites per person per day).

    Args:
        state: State vector
        biting_rate: Biting rate per vector per day
        n_immunity: Number of immunity levels
    """
    # Get vector indices
    idx_v_l, idx_v_s, idx_v_e, idx_v_i = get_vector_indices(n_immunity)

    # Get human population
    total_pop = 0.0
    for a in range(N_AGES):
        for i in range(n_immunity):
            total_pop = total_pop + state[_idx_s(a, i, n_immunity)]
            for m in range(N_MOI):
                total_pop = total_pop + state[_idx_i_early(a, i, m, n_immunity)] + state[_idx_i_late(a, i, m, n_immunity)]

    # Get vector populations
    V_S = state[idx_v_s]
    V_E = state[idx_v_e]
    V_I = state[idx_v_i]

    adult_vectors = V_S + V_E + V_I

    def compute_eir():
        infectious_frac = V_I / adult_vectors
        return biting_rate * adult_vectors / total_pop * infectious_frac

    return jax.lax.cond(
        jnp.logical_and(total_pop > 0, adult_vectors > 0),
        compute_eir,
        lambda: 0.0
    )
