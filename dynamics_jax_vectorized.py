"""
Fully vectorized JAX dynamics for fast autodiff calibration.

This replaces the Python for-loops in dynamics_jax.py with pure JAX
array operations, enabling efficient JIT compilation and ~100x speedup.
"""

import jax
import jax.numpy as jnp
from jax.experimental.ode import odeint
from functools import partial
from typing import Tuple, NamedTuple

from .core_jax import (
    JAXParams, N_AGES, N_MOI, N_VECTOR,
    DEFAULT_N_IMMUNITY, N_IMMUNITY,  # N_IMMUNITY for backward compat
    compute_state_size, get_vector_indices,
)
# Legacy imports for backward compatibility
from .core_jax import N_HUMAN, N_TOTAL, IDX_V_L, IDX_V_S, IDX_V_E, IDX_V_I


def _infer_n_immunity(state_size: int) -> int:
    """
    Infer n_immunity from state vector size.

    State size = N_AGES * n_immunity * (1 + 2 * N_MOI) + N_VECTOR
               = 4 * n_immunity * 7 + 4
    So n_immunity = (state_size - 4) / 28
    """
    n_human = state_size - N_VECTOR
    # n_human = N_AGES * n_immunity * (1 + 2 * N_MOI) = 4 * n_immunity * 7
    return n_human // (N_AGES * (1 + 2 * N_MOI))


def _reshape_human_state_static(y: jnp.ndarray, n_immunity: int) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Reshape flat state vector to structured arrays (static n_immunity).

    This version uses lax.dynamic_slice for compatibility with JAX tracing.

    Args:
        y: Flat state vector
        n_immunity: Number of immunity levels (must be Python int, not traced)

    Returns:
        S: (N_AGES, n_immunity) susceptible
        I_E: (N_AGES, n_immunity, N_MOI) early infected
        I_L: (N_AGES, n_immunity, N_MOI) late infected
    """
    n_s = N_AGES * n_immunity
    n_ie = N_AGES * n_immunity * N_MOI

    # Use direct slicing with static indices
    S = jax.lax.dynamic_slice(y, (0,), (n_s,)).reshape(N_AGES, n_immunity)
    I_E = jax.lax.dynamic_slice(y, (n_s,), (n_ie,)).reshape(N_AGES, n_immunity, N_MOI)
    I_L = jax.lax.dynamic_slice(y, (n_s + n_ie,), (n_ie,)).reshape(N_AGES, n_immunity, N_MOI)
    return S, I_E, I_L


def _reshape_human_state(y: jnp.ndarray, n_immunity: int = N_IMMUNITY) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Reshape flat state vector to structured arrays.

    Args:
        y: Flat state vector
        n_immunity: Number of immunity levels

    Returns:
        S: (N_AGES, n_immunity) susceptible
        I_E: (N_AGES, n_immunity, N_MOI) early infected
        I_L: (N_AGES, n_immunity, N_MOI) late infected
    """
    n_s = N_AGES * n_immunity
    n_ie = N_AGES * n_immunity * N_MOI

    S = y[:n_s].reshape(N_AGES, n_immunity)
    I_E = y[n_s:n_s + n_ie].reshape(N_AGES, n_immunity, N_MOI)
    I_L = y[n_s + n_ie:n_s + 2 * n_ie].reshape(N_AGES, n_immunity, N_MOI)
    return S, I_E, I_L


def _flatten_human_derivatives(dS: jnp.ndarray, dI_E: jnp.ndarray, dI_L: jnp.ndarray) -> jnp.ndarray:
    """Flatten structured derivatives back to vector."""
    return jnp.concatenate([
        dS.flatten(),
        dI_E.flatten(),
        dI_L.flatten(),
    ])


def compute_derivatives_vectorized(y: jnp.ndarray, t: float, params: JAXParams) -> jnp.ndarray:
    """
    Fully vectorized derivative computation.

    Uses JAX array operations instead of Python loops for ~100x speedup.
    Supports variable number of immunity levels via params.n_immunity.

    Note: Not decorated with @jax.jit directly since it's called from within
    odeint which handles tracing. n_immunity is extracted at trace time.
    """
    eps = 1e-8
    y = jnp.maximum(y, 0.0)

    # Get n_immunity - this should be a static Python int at trace time
    # since JAXParams is a NamedTuple and n_immunity is typed as int
    n_immunity = params.n_immunity

    # Get vector indices based on n_immunity (computed at trace time)
    n_human = N_AGES * n_immunity * (1 + 2 * N_MOI)
    idx_v_l = n_human
    idx_v_s = n_human + 1
    idx_v_e = n_human + 2
    idx_v_i = n_human + 3

    # Compute slice indices at trace time
    n_s = N_AGES * n_immunity
    n_ie = N_AGES * n_immunity * N_MOI

    # Extract compartments using static slicing
    S = y[:n_s].reshape(N_AGES, n_immunity)
    I_E = y[n_s:n_s + n_ie].reshape(N_AGES, n_immunity, N_MOI)
    I_L = y[n_s + n_ie:n_s + 2 * n_ie].reshape(N_AGES, n_immunity, N_MOI)
    V_L, V_S, V_E, V_I = y[idx_v_l], y[idx_v_s], y[idx_v_e], y[idx_v_i]

    # Population by age: sum over immunity and infection states
    N_age = S.sum(axis=1) + I_E.sum(axis=(1, 2)) + I_L.sum(axis=(1, 2))  # (N_AGES,)
    N_total = N_age.sum() + eps

    # Human infectiousness: weighted sum over immunity and MOI
    # infectiousness_early[i] * moi_mult[m] * I_E[a,i,m]
    inf_weights_E = params.infectiousness_early[:, None] * params.moi_mult[None, :]  # (N_IMMUNITY, N_MOI)
    inf_weights_L = params.infectiousness_late[:, None] * params.moi_mult[None, :]

    total_infectiousness = (
        (I_E * inf_weights_E[None, :, :]).sum() +
        (I_L * inf_weights_L[None, :, :]).sum()
    )

    # Force of infection
    adult_vectors = V_S + V_E + V_I + eps
    lambda_v = params.a_eff * total_infectiousness / N_total
    m_ratio = adult_vectors / N_total

    # Compute lambda_h based on mode: input EIR vs vector dynamics
    # Input EIR mode: direct force of infection from specified EIR
    # Vector dynamics mode: compute from infectious vector population
    lambda_h_vector = (m_ratio * params.a_eff * params.vector_to_human_prob * V_I / adult_vectors)
    lambda_h_input = (params.input_eir / 365.0) * params.vector_to_human_prob

    lambda_h_base = jnp.where(
        params.input_eir > 0,
        lambda_h_input,
        lambda_h_vector
    )

    # Compute population-weighted average biting multiplier for normalization
    # This ensures the population-average EIR matches the input/vector-derived value
    avg_biting_mult = (params.age_distribution * params.age_biting_mult).sum()

    # Age- and immunity-specific force of infection: (N_AGES, n_immunity)
    # Includes surface-area-dependent biting rate (younger = smaller = fewer bites)
    # Normalized so population-weighted average equals lambda_h_base
    lambda_h = (lambda_h_base *
                (params.age_biting_mult[:, None] / avg_biting_mult) *  # (N_AGES, 1), normalized
                (1 - params.immunity_protection[None, :]) *  # (1, n_immunity)
                (1 - params.vaccine_protect))  # scalar

    # Clearance rates by immunity: (N_IMMUNITY,)
    clearance = params.base_clearance_rate * params.immunity_clearance_mult

    # Treatment probabilities by immunity and age
    # clinical_prob * age_clinical_mult, capped at 1
    treat_prob_E = jnp.minimum(
        params.clinical_prob_early[:, None] * params.age_clinical_mult[None, :],
        1.0
    ).T  # (N_AGES, N_IMMUNITY)
    treat_prob_L = jnp.minimum(
        params.clinical_prob_late[:, None] * params.age_clinical_mult[None, :],
        1.0
    ).T

    treatment_rate = params.treatment_seeking_rate * params.drug_efficacy * params.treatment_mult

    # Aging rates
    aging_out = jnp.where(
        jnp.arange(N_AGES) < N_AGES - 1,
        1.0 / (params.age_widths * 365),
        0.0
    )  # (N_AGES,)
    aging_in = jnp.concatenate([jnp.array([0.0]), aging_out[:-1]])  # (N_AGES,)

    # Death rates by age
    death_rate = params.death_rate * params.age_death_mult  # (N_AGES,)

    # Birth rate (only into age 0, immunity 0)
    birth = params.birth_rate * N_total

    # =========== Susceptible dynamics ===========
    # Recovery from MOI=0 (natural clearance)
    recovery_natural = clearance[None, :] * (I_E[:, :, 0] + I_L[:, :, 0])  # (N_AGES, N_IMMUNITY)

    # Recovery from treatment (sum over MOI)
    recovery_treat = (
        treatment_rate * treat_prob_E * I_E.sum(axis=2) +
        treatment_rate * treat_prob_L * I_L.sum(axis=2)
    )  # (N_AGES, N_IMMUNITY)

    # Infection out (lambda_h is now (N_AGES, n_immunity))
    infection_out = lambda_h * S  # (N_AGES, n_immunity)

    # Immunity waning (high -> medium -> low)
    imm_wane_out = jnp.where(
        jnp.arange(n_immunity)[None, :] > 0,
        params.immunity_wane_rate * S,
        0.0
    )
    imm_wane_in = jnp.concatenate([
        imm_wane_out[:, 1:],
        jnp.zeros((N_AGES, 1))
    ], axis=1)

    # Aging
    S_age_in = jnp.concatenate([
        jnp.zeros((1, n_immunity)),
        aging_in[1:, None] * S[:-1, :]
    ], axis=0)

    # Birth (only age 0, immunity 0)
    S_birth = jnp.zeros((N_AGES, n_immunity))
    S_birth = S_birth.at[0, 0].set(birth)

    dS = (
        S_birth + recovery_natural + recovery_treat
        - infection_out
        - death_rate[:, None] * S
        - aging_out[:, None] * S + S_age_in
        + imm_wane_in - imm_wane_out
    )

    # =========== Early infected dynamics ===========
    # New infections (into MOI=0)
    new_infection = jnp.zeros((N_AGES, n_immunity, N_MOI))
    new_infection = new_infection.at[:, :, 0].set(infection_out)

    # Superinfection within early (MOI increases)
    superinf_in_E = jnp.zeros((N_AGES, n_immunity, N_MOI))
    superinf_in_E = superinf_in_E.at[:, :, 1:].set(
        lambda_h[:, :, None] * I_E[:, :, :-1]
    )
    superinf_out_E = jnp.where(
        jnp.arange(N_MOI)[None, None, :] < N_MOI - 1,
        lambda_h[:, :, None] * I_E,
        0.0
    )

    # Superinfection from late stage (reactivates to early)
    superinf_from_L = jnp.zeros((N_AGES, n_immunity, N_MOI))
    superinf_from_L = superinf_from_L.at[:, :, 1:].set(
        lambda_h[:, :, None] * I_L[:, :, :-1]
    )
    # Also add superinfection staying at max MOI
    superinf_from_L = superinf_from_L.at[:, :, -1].add(
        lambda_h * I_L[:, :, -1]
    )

    # Partial clearance (MOI decreases)
    partial_in_E = jnp.zeros((N_AGES, n_immunity, N_MOI))
    partial_in_E = partial_in_E.at[:, :, :-1].set(
        clearance[None, :, None] * I_E[:, :, 1:]
    )
    partial_out_E = jnp.where(
        jnp.arange(N_MOI)[None, None, :] > 0,
        clearance[None, :, None] * I_E,
        0.0
    )

    # Full clearance (MOI=0 only)
    full_clear_E = jnp.zeros((N_AGES, n_immunity, N_MOI))
    full_clear_E = full_clear_E.at[:, :, 0].set(clearance[None, :] * I_E[:, :, 0])

    # Stage transition and treatment
    to_late = params.early_to_late_rate * I_E
    treat_out_E = treatment_rate * treat_prob_E[:, :, None] * I_E

    # Immunity building (Low -> Medium -> High) while infected
    # Rate modulated by MOI and saturates at high immunity levels
    # Saturation: build rate decreases as exp(-saturation * immunity_frac)
    imm_frac = jnp.arange(n_immunity) / jnp.maximum(n_immunity - 1, 1)  # (n_immunity,)
    saturation_factor = jnp.exp(-params.immunity_build_saturation * imm_frac)  # (n_immunity,)
    build_rate = (params.immunity_build_rate *
                  saturation_factor[None, :, None] *
                  params.moi_immunity_mult[None, None, :])  # (1, n_immunity, N_MOI)

    # Building out: people leaving current immunity level (except High)
    imm_build_out_E = jnp.where(
        jnp.arange(n_immunity)[None, :, None] < n_immunity - 1,
        build_rate * I_E,
        0.0
    )
    # Building in: people arriving from lower immunity level (except Low)
    imm_build_in_E = jnp.concatenate([
        jnp.zeros((N_AGES, 1, N_MOI)),
        imm_build_out_E[:, :-1, :]
    ], axis=1)

    # Aging for early infected
    I_E_age_in = jnp.concatenate([
        jnp.zeros((1, n_immunity, N_MOI)),
        aging_in[1:, None, None] * I_E[:-1, :, :]
    ], axis=0)

    dI_E = (
        new_infection + superinf_in_E - superinf_out_E + superinf_from_L
        + partial_in_E - partial_out_E - full_clear_E
        - to_late - treat_out_E
        - death_rate[:, None, None] * I_E
        - aging_out[:, None, None] * I_E + I_E_age_in
        + imm_build_in_E - imm_build_out_E  # immunity building
    )

    # =========== Late infected dynamics ===========
    # From early stage
    from_early = to_late

    # Superinfection out (goes to early stage, already counted above)
    superinf_out_L = lambda_h[:, :, None] * I_L

    # Partial clearance
    partial_in_L = jnp.zeros((N_AGES, n_immunity, N_MOI))
    partial_in_L = partial_in_L.at[:, :, :-1].set(
        clearance[None, :, None] * I_L[:, :, 1:]
    )
    partial_out_L = jnp.where(
        jnp.arange(N_MOI)[None, None, :] > 0,
        clearance[None, :, None] * I_L,
        0.0
    )

    # Full clearance (MOI=0 only)
    full_clear_L = jnp.zeros((N_AGES, n_immunity, N_MOI))
    full_clear_L = full_clear_L.at[:, :, 0].set(clearance[None, :] * I_L[:, :, 0])

    # Treatment
    treat_out_L = treatment_rate * treat_prob_L[:, :, None] * I_L

    # Immunity building for late infected (same logic as early)
    imm_build_out_L = jnp.where(
        jnp.arange(n_immunity)[None, :, None] < n_immunity - 1,
        build_rate * I_L,
        0.0
    )
    imm_build_in_L = jnp.concatenate([
        jnp.zeros((N_AGES, 1, N_MOI)),
        imm_build_out_L[:, :-1, :]
    ], axis=1)

    # Aging
    I_L_age_in = jnp.concatenate([
        jnp.zeros((1, n_immunity, N_MOI)),
        aging_in[1:, None, None] * I_L[:-1, :, :]
    ], axis=0)

    dI_L = (
        from_early - superinf_out_L
        + partial_in_L - partial_out_L - full_clear_L
        - treat_out_L
        - death_rate[:, None, None] * I_L
        - aging_out[:, None, None] * I_L + I_L_age_in
        + imm_build_in_L - imm_build_out_L  # immunity building
    )

    # =========== Vector dynamics ===========
    r_larval = 0.5
    emergence_rate = 1.0 / params.larval_duration
    sporogony_rate = 1.0 / params.eip_days

    # Larval dynamics
    dV_L = jnp.where(
        params.K_L > 0,
        r_larval * V_L * (1 - V_L / params.K_L) - emergence_rate * V_L,
        -emergence_rate * V_L
    )

    dV_S = emergence_rate * V_L - lambda_v * V_S - params.mu_v_eff * V_S
    dV_E = lambda_v * V_S - sporogony_rate * V_E - params.mu_v_eff * V_E
    dV_I = sporogony_rate * V_E - params.mu_v_eff * V_I

    # Combine all derivatives
    dy_human = _flatten_human_derivatives(dS, dI_E, dI_L)
    dy_vector = jnp.array([dV_L, dV_S, dV_E, dV_I])

    # Build full derivative vector
    # Note: Vector compartments are always the last 4 indices
    n_total = compute_state_size(n_immunity)
    dy = jnp.zeros(n_total)
    dy = dy.at[:n_total - N_VECTOR].set(dy_human)
    dy = dy.at[idx_v_l].set(dV_L)
    dy = dy.at[idx_v_s].set(dV_S)
    dy = dy.at[idx_v_e].set(dV_E)
    dy = dy.at[idx_v_i].set(dV_I)

    return dy


def run_model_vectorized(
    y0: jnp.ndarray,
    t_span: Tuple[float, float],
    params: JAXParams,
    n_steps: int = 100,
) -> jnp.ndarray:
    """Run model using vectorized derivatives."""
    t_eval = jnp.linspace(t_span[0], t_span[1], n_steps)

    def deriv_fn(y, t):
        return compute_derivatives_vectorized(y, t, params)

    solution = odeint(deriv_fn, y0, t_eval)
    return solution[-1]


@partial(jax.jit, static_argnums=(1, 2, 3))
def run_model_jit(
    y0: jnp.ndarray,
    params: JAXParams,
    t_end: float = 30 * 365.0,
    n_steps: int = 100,
) -> jnp.ndarray:
    """
    Properly JIT-compiled model run.

    Note: params must be passed as a static argument for proper caching.
    This means different param values will trigger recompilation, but
    the same params will be cached.
    """
    t_eval = jnp.linspace(0.0, t_end, n_steps)

    def deriv_fn(y, t):
        return compute_derivatives_vectorized(y, t, params)

    solution = odeint(deriv_fn, y0, t_eval)
    return solution[-1]


def run_model_for_calibration(
    y0: jnp.ndarray,
    params: JAXParams,
    years: int = 30,
    n_steps: int = 100,
) -> jnp.ndarray:
    """
    Model run optimized for calibration - JIT compiles the full odeint.

    Uses a closure-based approach that allows JAX to trace through
    the entire solve for proper JIT caching.
    """
    t_eval = jnp.linspace(0.0, float(years * 365), n_steps)

    def deriv_fn(y, t):
        return compute_derivatives_vectorized(y, t, params)

    solution = odeint(deriv_fn, y0, t_eval)
    return solution[-1]


@partial(jax.jit, static_argnums=(3,))
def run_model_vectorized_jit(
    y0: jnp.ndarray,
    t_span: Tuple[float, float],
    params: JAXParams,
    n_steps: int = 100,
) -> jnp.ndarray:
    """JIT-compiled vectorized model run."""
    return run_model_vectorized(y0, t_span, params, n_steps)


def compute_prevalence_vectorized(state: jnp.ndarray, n_immunity: int = N_IMMUNITY) -> float:
    """Compute overall prevalence using vectorized operations.

    Args:
        state: State vector
        n_immunity: Number of immunity levels
    """
    S, I_E, I_L = _reshape_human_state(state, n_immunity)
    total_pop = S.sum() + I_E.sum() + I_L.sum()
    total_infected = I_E.sum() + I_L.sum()
    return total_infected / (total_pop + 1e-8)


def compute_prevalence_by_age_vectorized(state: jnp.ndarray, n_immunity: int = N_IMMUNITY) -> jnp.ndarray:
    """Compute prevalence by age using vectorized operations.

    Args:
        state: State vector
        n_immunity: Number of immunity levels
    """
    S, I_E, I_L = _reshape_human_state(state, n_immunity)

    # Sum over immunity and MOI for each age
    pop_by_age = S.sum(axis=1) + I_E.sum(axis=(1, 2)) + I_L.sum(axis=(1, 2))
    infected_by_age = I_E.sum(axis=(1, 2)) + I_L.sum(axis=(1, 2))

    return infected_by_age / (pop_by_age + 1e-8)


def compute_detected_prevalence_by_age_vectorized(
    state: jnp.ndarray,
    params,
) -> jnp.ndarray:
    """
    Compute RDT-detected prevalence by age using vectorized operations.

    Detection probability varies by:
    - Stage: early (high parasitemia) vs late (low parasitemia)
    - Immunity: higher immunity = lower parasite density = lower detection

    This is what surveys/RDTs actually measure, not true prevalence.
    """
    n_immunity = params.n_immunity
    S, I_E, I_L = _reshape_human_state(state, n_immunity)

    # Get detection probabilities [n_immunity]
    detection_early = params.detection_early  # shape: (n_immunity,)
    detection_late = params.detection_late    # shape: (n_immunity,)

    # Broadcast detection over immunity dimension
    # I_E, I_L have shape (n_ages, n_immunity, n_moi)
    # detection has shape (n_immunity,) -> expand to (1, n_immunity, 1)
    det_early = detection_early[None, :, None]
    det_late = detection_late[None, :, None]

    # Detected infections (weighted by detection probability)
    detected_early = I_E * det_early
    detected_late = I_L * det_late

    # Sum over immunity and MOI for each age
    pop_by_age = S.sum(axis=1) + I_E.sum(axis=(1, 2)) + I_L.sum(axis=(1, 2))
    detected_by_age = detected_early.sum(axis=(1, 2)) + detected_late.sum(axis=(1, 2))

    return detected_by_age / (pop_by_age + 1e-8)


def compute_immunity_distribution_by_age_vectorized(
    state: jnp.ndarray, n_immunity: int = N_IMMUNITY
) -> jnp.ndarray:
    """Compute population fraction at each immunity level per age group.

    Returns:
        Array of shape (N_AGES, n_immunity) with fraction of population
        at each immunity level for each age group.
    """
    S, I_E, I_L = _reshape_human_state(state, n_immunity)
    # Population by (age, immunity): sum S + sum_moi(I_E) + sum_moi(I_L)
    pop_by_age_imm = S + I_E.sum(axis=2) + I_L.sum(axis=2)  # (N_AGES, n_immunity)
    pop_by_age = pop_by_age_imm.sum(axis=1, keepdims=True)  # (N_AGES, 1)
    return pop_by_age_imm / (pop_by_age + 1e-8)


def compute_mean_immunity_by_age_vectorized(
    state: jnp.ndarray, n_immunity: int = N_IMMUNITY
) -> jnp.ndarray:
    """Compute mean immunity fraction per age group.

    Returns:
        Array of shape (N_AGES,) with mean immunity level (0-1) per age group.
    """
    dist = compute_immunity_distribution_by_age_vectorized(state, n_immunity)
    # Immunity fraction: 0, 1/(n-1), 2/(n-1), ..., 1
    imm_frac = jnp.arange(n_immunity) / jnp.maximum(n_immunity - 1, 1)
    return (dist * imm_frac[None, :]).sum(axis=1)
