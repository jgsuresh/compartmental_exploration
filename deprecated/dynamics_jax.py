"""
DEPRECATED: Loop-based JAX dynamics.

This module is superseded by dynamics_jax_vectorized.py.
Shared infrastructure (JAXParams, constants, etc.) lives in core_jax.py.

Kept for reference only. The loop-based derivatives are missing immunity
building, age-dependent biting, and hardcode N_IMMUNITY=3.
"""

import jax
import jax.numpy as jnp
from jax.experimental.ode import odeint
from functools import partial
from typing import Tuple

# Re-export shared infrastructure from core_jax for backward compatibility
from ..core_jax import (
    JAXParams,
    N_AGES, N_MOI, N_VECTOR,
    DEFAULT_N_IMMUNITY, N_IMMUNITY, N_HUMAN, N_TOTAL,
    IDX_V_L, IDX_V_S, IDX_V_E, IDX_V_I,
    compute_state_size, get_vector_indices,
    _idx_s, _idx_i_early, _idx_i_late,
    get_initial_immunity_distribution,
    initialize_state_jax,
    compute_eir_jax,
)


@jax.jit
def compute_derivatives_jax(y: jnp.ndarray, t: float, params: JAXParams) -> jnp.ndarray:
    """
    DEPRECATED: Use compute_derivatives_vectorized from dynamics_jax_vectorized instead.

    This loop-based version is missing immunity building, age-dependent biting,
    and hardcodes N_IMMUNITY=3. It is kept only for reference.
    """
    y = jnp.maximum(y, 0.0)

    V_L = y[IDX_V_L]
    V_S = y[IDX_V_S]
    V_E = y[IDX_V_E]
    V_I = y[IDX_V_I]

    N_h = jnp.zeros(N_AGES)
    N_h_total = 0.0

    for a in range(N_AGES):
        age_pop = 0.0
        for i in range(N_IMMUNITY):
            s_idx = a * N_IMMUNITY + i
            age_pop = age_pop + y[s_idx]
            for m in range(N_MOI):
                ie_idx = 12 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                il_idx = 48 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                age_pop = age_pop + y[ie_idx] + y[il_idx]
        N_h = N_h.at[a].set(age_pop)
        N_h_total = N_h_total + age_pop

    N_h_total = jnp.maximum(N_h_total, 1.0)

    total_infectiousness = 0.0
    for a in range(N_AGES):
        for i in range(N_IMMUNITY):
            for m in range(N_MOI):
                moi_m = params.moi_mult[m]
                ie_idx = 12 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                il_idx = 48 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                total_infectiousness = total_infectiousness + params.infectiousness_early[i] * moi_m * y[ie_idx]
                total_infectiousness = total_infectiousness + params.infectiousness_late[i] * moi_m * y[il_idx]

    eps = 1e-6
    lambda_v = params.a_eff * total_infectiousness / (N_h_total + eps)
    adult_vectors = V_S + V_E + V_I
    adult_vectors_safe = jnp.maximum(adult_vectors, eps)
    m_ratio = adult_vectors_safe / (N_h_total + eps)
    lambda_h_base = m_ratio * params.a_eff * params.vector_to_human_prob * V_I / (adult_vectors_safe + eps)

    r_larval = 0.5
    emergence_rate = 1.0 / params.larval_duration
    sporogony_rate = 1.0 / params.eip_days

    dy = jnp.zeros(N_TOTAL)

    dy_V_L = jax.lax.cond(
        params.K_L > 0,
        lambda: r_larval * V_L * (1 - V_L / params.K_L) - emergence_rate * V_L,
        lambda: -emergence_rate * V_L
    )
    dy = dy.at[IDX_V_L].set(dy_V_L)
    dy = dy.at[IDX_V_S].set(emergence_rate * V_L - lambda_v * V_S - params.mu_v_eff * V_S)
    dy = dy.at[IDX_V_E].set(lambda_v * V_S - sporogony_rate * V_E - params.mu_v_eff * V_E)
    dy = dy.at[IDX_V_I].set(sporogony_rate * V_E - params.mu_v_eff * V_I)

    treatment_rate = params.treatment_seeking_rate * params.drug_efficacy * params.treatment_mult
    early_to_late = params.early_to_late_rate

    for a in range(N_AGES):
        birth_in = jax.lax.cond(a == 0, lambda: params.birth_rate * N_h_total, lambda: 0.0)
        death_base = params.death_rate * params.age_death_mult[a]
        age_clin = params.age_clinical_mult[a]

        aging_out = jax.lax.cond(a < N_AGES - 1, lambda: 1.0 / (params.age_widths[a] * 365), lambda: 0.0)
        age_in_rate = jax.lax.cond(a > 0, lambda: 1.0 / (params.age_widths[a - 1] * 365), lambda: 0.0)

        for i in range(N_IMMUNITY):
            imm_protect = params.immunity_protection[i]
            clearance = params.base_clearance_rate * params.immunity_clearance_mult[i]
            lambda_h = lambda_h_base * (1 - imm_protect) * (1 - params.vaccine_protect)

            treat_prob_e = jnp.minimum(params.clinical_prob_early[i] * age_clin, 1.0)
            treat_prob_l = jnp.minimum(params.clinical_prob_late[i] * age_clin, 1.0)

            s_idx = a * N_IMMUNITY + i
            S_val = y[s_idx]
            infection_out = lambda_h * S_val

            ie0 = 12 + a * (N_IMMUNITY * N_MOI) + i * N_MOI
            il0 = 48 + a * (N_IMMUNITY * N_MOI) + i * N_MOI
            recovery_in = clearance * (y[ie0] + y[il0])

            for m in range(N_MOI):
                ie_m = 12 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                il_m = 48 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                recovery_in = recovery_in + treatment_rate * treat_prob_e * y[ie_m]
                recovery_in = recovery_in + treatment_rate * treat_prob_l * y[il_m]

            imm_wane_out = jax.lax.cond(i > 0, lambda: params.immunity_wane_rate * S_val, lambda: 0.0)
            imm_wane_in = jax.lax.cond(
                i < N_IMMUNITY - 1,
                lambda: params.immunity_wane_rate * y[a * N_IMMUNITY + i + 1],
                lambda: 0.0
            )

            age_in = jax.lax.cond(
                a > 0,
                lambda: age_in_rate * y[(a - 1) * N_IMMUNITY + i],
                lambda: 0.0
            )

            birth = jax.lax.cond(jnp.logical_and(i == 0, a == 0), lambda: birth_in, lambda: 0.0)

            dy_s = (birth + recovery_in - infection_out
                    - death_base * S_val - aging_out * S_val + age_in
                    + imm_wane_in - imm_wane_out)
            dy = dy.at[s_idx].set(dy_s)

            for m in range(N_MOI):
                ie_idx = 12 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                IE_val = y[ie_idx]

                new_infection = jax.lax.cond(m == 0, lambda: infection_out, lambda: 0.0)

                superinf_in_E = jax.lax.cond(
                    m > 0,
                    lambda: lambda_h * y[12 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m - 1],
                    lambda: 0.0
                )
                superinf_out_E = jax.lax.cond(m < N_MOI - 1, lambda: lambda_h * IE_val, lambda: 0.0)

                superinf_from_L = jax.lax.cond(
                    m > 0,
                    lambda: lambda_h * y[48 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m - 1],
                    lambda: 0.0
                )
                superinf_from_L = jax.lax.cond(
                    m == N_MOI - 1,
                    lambda: superinf_from_L + lambda_h * y[48 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m],
                    lambda: superinf_from_L
                )

                partial_in_E = jax.lax.cond(
                    m < N_MOI - 1,
                    lambda: clearance * y[12 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m + 1],
                    lambda: 0.0
                )
                partial_out_E = jax.lax.cond(m > 0, lambda: clearance * IE_val, lambda: 0.0)
                full_clear_E = jax.lax.cond(m == 0, lambda: clearance * IE_val, lambda: 0.0)

                to_late = early_to_late * IE_val
                treat_out = treatment_rate * treat_prob_e * IE_val

                age_in_ie = jax.lax.cond(
                    a > 0,
                    lambda: age_in_rate * y[12 + (a - 1) * (N_IMMUNITY * N_MOI) + i * N_MOI + m],
                    lambda: 0.0
                )

                dy_ie = (new_infection + superinf_in_E - superinf_out_E + superinf_from_L
                         + partial_in_E - partial_out_E - full_clear_E
                         - to_late - treat_out
                         - death_base * IE_val - aging_out * IE_val + age_in_ie)
                dy = dy.at[ie_idx].set(dy_ie)

            for m in range(N_MOI):
                il_idx = 48 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                IL_val = y[il_idx]

                ie_m = 12 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                from_early = early_to_late * y[ie_m]

                superinf_out_L = lambda_h * IL_val

                partial_in_L = jax.lax.cond(
                    m < N_MOI - 1,
                    lambda: clearance * y[48 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m + 1],
                    lambda: 0.0
                )
                partial_out_L = jax.lax.cond(m > 0, lambda: clearance * IL_val, lambda: 0.0)
                full_clear_L = jax.lax.cond(m == 0, lambda: clearance * IL_val, lambda: 0.0)

                treat_out = treatment_rate * treat_prob_l * IL_val

                age_in_il = jax.lax.cond(
                    a > 0,
                    lambda: age_in_rate * y[48 + (a - 1) * (N_IMMUNITY * N_MOI) + i * N_MOI + m],
                    lambda: 0.0
                )

                dy_il = (from_early - superinf_out_L
                         + partial_in_L - partial_out_L - full_clear_L
                         - treat_out
                         - death_base * IL_val - aging_out * IL_val + age_in_il)
                dy = dy.at[il_idx].set(dy_il)

    return dy


def run_model_jax(
    y0: jnp.ndarray,
    t_span: Tuple[float, float],
    params: JAXParams,
    n_steps: int = 100,
) -> jnp.ndarray:
    """DEPRECATED: Use run_model_vectorized from dynamics_jax_vectorized instead."""
    t_eval = jnp.linspace(t_span[0], t_span[1], n_steps)

    def deriv_fn(y, t):
        return compute_derivatives_jax(y, t, params)

    solution = odeint(deriv_fn, y0, t_eval)
    return solution[-1]


@partial(jax.jit, static_argnums=(3,))
def run_model_jax_jit(
    y0: jnp.ndarray,
    t_span: Tuple[float, float],
    params: JAXParams,
    n_steps: int = 100,
) -> jnp.ndarray:
    """DEPRECATED: Use run_model_vectorized_jit from dynamics_jax_vectorized instead."""
    return run_model_jax(y0, t_span, params, n_steps)


def run_model_batch(
    y0_batch: jnp.ndarray,
    t_span: Tuple[float, float],
    params_batch: JAXParams,
    n_steps: int = 100,
) -> jnp.ndarray:
    """DEPRECATED: Use vmap over run_model_vectorized from dynamics_jax_vectorized instead."""
    vmapped_run = jax.vmap(
        lambda y0, params: run_model_jax(y0, t_span, params, n_steps),
        in_axes=(0, 0)
    )
    return vmapped_run(y0_batch, params_batch)


def compute_prevalence_jax(state: jnp.ndarray, n_immunity: int = N_IMMUNITY) -> float:
    """DEPRECATED: Use compute_prevalence_vectorized from dynamics_jax_vectorized."""
    total_pop = 0.0
    total_infected = 0.0

    for a in range(N_AGES):
        for i in range(n_immunity):
            total_pop = total_pop + state[_idx_s(a, i, n_immunity)]
            for m in range(N_MOI):
                early = state[_idx_i_early(a, i, m, n_immunity)]
                late = state[_idx_i_late(a, i, m, n_immunity)]
                total_pop = total_pop + early + late
                total_infected = total_infected + early + late

    eps = 1e-8
    return total_infected / (total_pop + eps)


def compute_prevalence_by_age_jax(state: jnp.ndarray, n_immunity: int = N_IMMUNITY) -> jnp.ndarray:
    """DEPRECATED: Use compute_prevalence_by_age_vectorized from dynamics_jax_vectorized."""
    prev = jnp.zeros(N_AGES)
    eps = 1e-8

    for a in range(N_AGES):
        age_pop = 0.0
        age_infected = 0.0

        for i in range(n_immunity):
            age_pop = age_pop + state[_idx_s(a, i, n_immunity)]
            for m in range(N_MOI):
                early = state[_idx_i_early(a, i, m, n_immunity)]
                late = state[_idx_i_late(a, i, m, n_immunity)]
                age_pop = age_pop + early + late
                age_infected = age_infected + early + late

        prev = prev.at[a].set(age_infected / (age_pop + eps))

    return prev
