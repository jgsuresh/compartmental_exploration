"""
ODE system for compartmental malaria model.

DEPRECATED: This numpy/numba backend (N_IMMUNITY=3 fixed) is superseded by
dynamics_jax_vectorized.py which supports variable n_immunity, immunity
building, and age-dependent biting. Kept for reference and legacy callers.

State vector (88 compartments):
  - S[a,i]: Susceptible, indices 0-11 (4 ages x 3 immunity)
  - I_Early[a,i,m]: Early-stage infected, indices 12-47 (4 ages x 3 immunity x 3 MOI)
  - I_Late[a,i,m]: Late-stage infected, indices 48-83 (4 ages x 3 immunity x 3 MOI)
  - V_L: Larvae, index 84
  - V_S: Susceptible vectors, index 85
  - V_E: Exposed vectors, index 86
  - V_I: Infectious vectors, index 87

Early stage: Acute infection with higher parasite density, detectability, infectiousness
Late stage: Chronic infection with lower parasite density, detectability, infectiousness
Superinfection on late-stage resets to early stage (new acute phase)
"""

import numpy as np
from typing import Callable, Optional
import numba

# Index constants
N_AGES = 4
N_IMMUNITY = 3
N_MOI = 3
N_HUMAN = 84
N_VECTOR = 4
N_TOTAL = N_HUMAN + N_VECTOR

# Vector indices
IDX_V_L = 84
IDX_V_S = 85
IDX_V_E = 86
IDX_V_I = 87

# Pre-computed index arrays for fast lookup (avoid function call overhead)
_IDX_S = np.zeros((N_AGES, N_IMMUNITY), dtype=np.int32)
_IDX_I_EARLY = np.zeros((N_AGES, N_IMMUNITY, N_MOI), dtype=np.int32)
_IDX_I_LATE = np.zeros((N_AGES, N_IMMUNITY, N_MOI), dtype=np.int32)

for _a in range(N_AGES):
    for _i in range(N_IMMUNITY):
        _IDX_S[_a, _i] = _a * N_IMMUNITY + _i
        for _m in range(N_MOI):
            _IDX_I_EARLY[_a, _i, _m] = 12 + _a * (N_IMMUNITY * N_MOI) + _i * N_MOI + _m
            _IDX_I_LATE[_a, _i, _m] = 48 + _a * (N_IMMUNITY * N_MOI) + _i * N_MOI + _m


def idx_S(age: int, imm: int) -> int:
    """Index for susceptible compartment."""
    return _IDX_S[age, imm]


def idx_I_Early(age: int, imm: int, moi: int) -> int:
    """Index for early-stage infected compartment."""
    return _IDX_I_EARLY[age, imm, moi]


def idx_I_Late(age: int, imm: int, moi: int) -> int:
    """Index for late-stage infected compartment."""
    return _IDX_I_LATE[age, imm, moi]


# Backwards compatibility aliases
idx_IA = idx_I_Early
idx_IC = idx_I_Late


@numba.jit(nopython=True, cache=True)
def _compute_derivatives_numba(
    y: np.ndarray,
    # Intervention effects
    a_eff: float,
    mu_v_eff: float,
    treatment_mult: float,
    vaccine_protect: float,
    # Scalar params
    vector_to_human_prob: float,
    larval_duration: float,
    eip_days: float,
    treatment_seeking_rate: float,
    drug_efficacy: float,
    early_to_late_rate: float,
    base_clearance_rate: float,
    immunity_wane_rate: float,
    birth_rate: float,
    death_rate: float,
    K_L: float,
    # Array params (must be contiguous)
    immunity_protection: np.ndarray,
    immunity_clearance_mult: np.ndarray,
    infectiousness_early: np.ndarray,
    infectiousness_late: np.ndarray,
    moi_mult: np.ndarray,
    clinical_prob_early: np.ndarray,
    clinical_prob_late: np.ndarray,
    age_death_mult: np.ndarray,
    age_clinical_mult: np.ndarray,
    age_widths: np.ndarray,
) -> np.ndarray:
    """Numba-compiled core of compute_derivatives."""
    dy = np.zeros(N_TOTAL)

    # Ensure non-negative
    for i in range(len(y)):
        if y[i] < 0:
            y[i] = 0.0

    # Extract vector compartments
    V_L = y[IDX_V_L]
    V_S = y[IDX_V_S]
    V_E = y[IDX_V_E]
    V_I = y[IDX_V_I]

    # --- Compute total human population ---
    N_h_total = 0.0
    N_h = np.zeros(N_AGES)
    for a in range(N_AGES):
        for i in range(N_IMMUNITY):
            s_idx = a * N_IMMUNITY + i
            N_h[a] += y[s_idx]
            for m in range(N_MOI):
                ie_idx = 12 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                il_idx = 48 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                N_h[a] += y[ie_idx] + y[il_idx]
        N_h_total += N_h[a]

    if N_h_total < 1:
        N_h_total = 1.0

    # --- Compute human infectiousness to vectors ---
    total_infectiousness = 0.0
    for a in range(N_AGES):
        for i in range(N_IMMUNITY):
            for m in range(N_MOI):
                moi_m = moi_mult[m]
                ie_idx = 12 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                il_idx = 48 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                total_infectiousness += infectiousness_early[i] * moi_m * y[ie_idx]
                total_infectiousness += infectiousness_late[i] * moi_m * y[il_idx]

    # --- Force of infection ---
    lambda_v = a_eff * total_infectiousness / N_h_total
    adult_vectors = V_S + V_E + V_I
    if adult_vectors < 1:
        adult_vectors = 1.0
    m_ratio = adult_vectors / N_h_total
    lambda_h_base = m_ratio * a_eff * vector_to_human_prob * V_I / adult_vectors

    # --- Vector dynamics ---
    r_larval = 0.5
    emergence_rate = 1.0 / larval_duration
    sporogony_rate = 1.0 / eip_days

    if K_L > 0:
        dy[IDX_V_L] = r_larval * V_L * (1 - V_L / K_L) - emergence_rate * V_L
    else:
        dy[IDX_V_L] = -emergence_rate * V_L

    dy[IDX_V_S] = emergence_rate * V_L - lambda_v * V_S - mu_v_eff * V_S
    dy[IDX_V_E] = lambda_v * V_S - sporogony_rate * V_E - mu_v_eff * V_E
    dy[IDX_V_I] = sporogony_rate * V_E - mu_v_eff * V_I

    # --- Human dynamics ---
    treatment_rate = treatment_seeking_rate * drug_efficacy * treatment_mult
    early_to_late = early_to_late_rate

    for a in range(N_AGES):
        # Age-specific parameters
        birth_in = birth_rate * N_h_total if a == 0 else 0.0
        death_base = death_rate * age_death_mult[a]
        age_clin = age_clinical_mult[a]

        # Aging rates
        aging_out = 1.0 / (age_widths[a] * 365) if a < N_AGES - 1 else 0.0
        age_in_rate = 1.0 / (age_widths[a - 1] * 365) if a > 0 else 0.0

        for i in range(N_IMMUNITY):
            # Immunity-specific parameters
            imm_protect = immunity_protection[i]
            clearance = base_clearance_rate * immunity_clearance_mult[i]
            lambda_h = lambda_h_base * (1 - imm_protect) * (1 - vaccine_protect)

            # Treatment probabilities
            treat_prob_e = clinical_prob_early[i] * age_clin
            if treat_prob_e > 1.0:
                treat_prob_e = 1.0
            treat_prob_l = clinical_prob_late[i] * age_clin
            if treat_prob_l > 1.0:
                treat_prob_l = 1.0

            # --- Susceptible dynamics ---
            s_idx = a * N_IMMUNITY + i
            S_val = y[s_idx]
            infection_out = lambda_h * S_val

            # Recovery from MOI=1 (natural clearance)
            ie0 = 12 + a * (N_IMMUNITY * N_MOI) + i * N_MOI
            il0 = 48 + a * (N_IMMUNITY * N_MOI) + i * N_MOI
            recovery_in = clearance * (y[ie0] + y[il0])

            # Recovery from treatment (all MOI)
            for m in range(N_MOI):
                ie_m = 12 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                il_m = 48 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                recovery_in += treatment_rate * treat_prob_e * y[ie_m]
                recovery_in += treatment_rate * treat_prob_l * y[il_m]

            # Immunity waning
            imm_wane_out = immunity_wane_rate * S_val if i > 0 else 0.0
            imm_wane_in = 0.0
            if i < N_IMMUNITY - 1:
                s_next = a * N_IMMUNITY + i + 1
                imm_wane_in = immunity_wane_rate * y[s_next]

            # Aging
            age_in = 0.0
            if a > 0:
                s_prev_age = (a - 1) * N_IMMUNITY + i
                age_in = age_in_rate * y[s_prev_age]

            # Birth
            birth = birth_in if (i == 0 and a == 0) else 0.0

            dy[s_idx] = (birth + recovery_in - infection_out
                         - death_base * S_val - aging_out * S_val + age_in
                         + imm_wane_in - imm_wane_out)

            # --- Early-stage infected dynamics ---
            for m in range(N_MOI):
                ie_idx = 12 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                IE_val = y[ie_idx]

                # New infections
                new_infection = infection_out if m == 0 else 0.0

                # Superinfection within early
                superinf_in_E = 0.0
                if m > 0:
                    ie_prev = 12 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m - 1
                    superinf_in_E = lambda_h * y[ie_prev]
                superinf_out_E = lambda_h * IE_val if m < N_MOI - 1 else 0.0

                # Superinfection from late
                superinf_from_L = 0.0
                if m > 0:
                    il_prev = 48 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m - 1
                    superinf_from_L = lambda_h * y[il_prev]
                if m == N_MOI - 1:
                    il_m = 48 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                    superinf_from_L += lambda_h * y[il_m]

                # Partial clearance
                partial_in_E = 0.0
                if m < N_MOI - 1:
                    ie_next = 12 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m + 1
                    partial_in_E = clearance * y[ie_next]
                partial_out_E = clearance * IE_val if m > 0 else 0.0
                full_clear_E = clearance * IE_val if m == 0 else 0.0

                # Stage transition and treatment
                to_late = early_to_late * IE_val
                treat_out = treatment_rate * treat_prob_e * IE_val

                # Aging
                age_in_ie = 0.0
                if a > 0:
                    ie_prev_age = 12 + (a - 1) * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                    age_in_ie = age_in_rate * y[ie_prev_age]

                dy[ie_idx] = (new_infection + superinf_in_E - superinf_out_E + superinf_from_L
                              + partial_in_E - partial_out_E - full_clear_E
                              - to_late - treat_out
                              - death_base * IE_val - aging_out * IE_val + age_in_ie)

            # --- Late-stage infected dynamics ---
            for m in range(N_MOI):
                il_idx = 48 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                IL_val = y[il_idx]

                # From early
                ie_m = 12 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                from_early = early_to_late * y[ie_m]

                # Superinfection out
                superinf_out_L = lambda_h * IL_val

                # Partial clearance
                partial_in_L = 0.0
                if m < N_MOI - 1:
                    il_next = 48 + a * (N_IMMUNITY * N_MOI) + i * N_MOI + m + 1
                    partial_in_L = clearance * y[il_next]
                partial_out_L = clearance * IL_val if m > 0 else 0.0
                full_clear_L = clearance * IL_val if m == 0 else 0.0

                # Treatment
                treat_out = treatment_rate * treat_prob_l * IL_val

                # Aging
                age_in_il = 0.0
                if a > 0:
                    il_prev_age = 48 + (a - 1) * (N_IMMUNITY * N_MOI) + i * N_MOI + m
                    age_in_il = age_in_rate * y[il_prev_age]

                dy[il_idx] = (from_early - superinf_out_L
                              + partial_in_L - partial_out_L - full_clear_L
                              - treat_out
                              - death_base * IL_val - aging_out * IL_val + age_in_il)

    return dy


def compute_derivatives(
    t: float,
    y: np.ndarray,
    params,
    interventions: Optional[dict] = None,
) -> np.ndarray:
    """
    Compute derivatives for all compartments.

    Args:
        t: Current time (days)
        y: State vector (88 values)
        params: Parameters object
        interventions: Dict of active interventions with their current effects

    Returns:
        Derivatives array (88 values)
    """
    # --- Compute intervention effects ---
    itn_block = 0.0
    itn_kill = 0.0
    irs_kill = 0.0
    treatment_mult = 1.0
    vaccine_protect = 0.0

    if interventions:
        for name, interv in interventions.items():
            effects = interv.get_effects(t)
            if "blocking" in effects:
                itn_block = max(itn_block, effects["blocking"])
            if "killing" in effects:
                if "ITN" in name:
                    itn_kill = max(itn_kill, effects["killing"])
                elif "IRS" in name:
                    irs_kill = max(irs_kill, effects["killing"])
            if "treatment_mult" in effects:
                treatment_mult = effects["treatment_mult"]
            if "vaccine_protection" in effects:
                vaccine_protect = max(vaccine_protect, effects["vaccine_protection"])

    # Effective biting rate and vector mortality
    a_eff = params.biting_rate * (1 - itn_block * params.indoor_biting_fraction)
    mu_v_eff = (params.vector_mortality
                + itn_kill * params.indoor_biting_fraction
                + irs_kill * params.indoor_biting_fraction)

    # Get larval capacity for this time
    K_L = params.get_larval_capacity(int(t))

    # Age widths for aging rates
    age_bins = np.array(params.age_bins)
    age_widths = age_bins[1:] - age_bins[:-1]

    # Call numba-compiled core function
    return _compute_derivatives_numba(
        y,
        a_eff,
        mu_v_eff,
        treatment_mult,
        vaccine_protect,
        params.vector_to_human_prob,
        params.larval_duration,
        params.eip_days,
        params.treatment_seeking_rate,
        params.drug_efficacy,
        params.early_to_late_rate,
        params.base_clearance_rate,
        params.immunity_wane_rate,
        params.birth_rate,
        params.death_rate,
        K_L,
        np.ascontiguousarray(params.immunity_protection),
        np.ascontiguousarray(params.immunity_clearance_mult),
        np.ascontiguousarray(params.infectiousness_early),
        np.ascontiguousarray(params.infectiousness_late),
        np.ascontiguousarray(params.moi_mult),
        np.ascontiguousarray(params.clinical_prob_early),
        np.ascontiguousarray(params.clinical_prob_late),
        np.ascontiguousarray(params.age_death_mult),
        np.ascontiguousarray(params.age_clinical_mult),
        np.ascontiguousarray(age_widths),
    )


def initialize_state(params, initial_prevalence: float = 0.1) -> np.ndarray:
    """
    Initialize state vector.

    Args:
        params: Parameters object
        initial_prevalence: Initial infection prevalence (0-1)

    Returns:
        Initial state vector (88 values)
    """
    y0 = np.zeros(N_TOTAL)

    # Distribute human population
    for a in range(N_AGES):
        pop_a = params.population * params.age_distribution[a]

        for i in range(N_IMMUNITY):
            # Start with most in low immunity
            if i == 0:
                imm_frac = 0.7
            elif i == 1:
                imm_frac = 0.2
            else:
                imm_frac = 0.1

            pop_ai = pop_a * imm_frac

            # Susceptible vs infected
            s_pop = pop_ai * (1 - initial_prevalence)
            inf_pop = pop_ai * initial_prevalence

            y0[idx_S(a, i)] = s_pop

            # Distribute infected across stages and MOI
            # Initially more in early stage (60%) vs late (40%)
            early_frac = 0.6
            late_frac = 0.4

            # MOI distribution: 70% MOI=1, 20% MOI=2, 10% MOI=3+
            moi_fracs = [0.7, 0.2, 0.1]

            for m in range(N_MOI):
                y0[idx_I_Early(a, i, m)] = inf_pop * early_frac * moi_fracs[m]
                y0[idx_I_Late(a, i, m)] = inf_pop * late_frac * moi_fracs[m]

    # Initialize vectors
    target_vector_ratio = 2.0
    total_vectors = params.population * target_vector_ratio

    y0[IDX_V_L] = total_vectors * 0.3
    y0[IDX_V_S] = total_vectors * 0.5
    y0[IDX_V_E] = total_vectors * 0.1 * initial_prevalence
    y0[IDX_V_I] = total_vectors * 0.1 * initial_prevalence

    return y0
