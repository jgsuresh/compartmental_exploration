"""
Output calculations for compartmental malaria model.

Provides functions to compute epidemiological metrics from model state.

Updated for early/late stage model structure.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple

from .dynamics import (
    N_AGES,
    N_IMMUNITY,
    N_MOI,
    IDX_V_L,
    IDX_V_S,
    IDX_V_E,
    IDX_V_I,
    idx_S,
    idx_I_Early,
    idx_I_Late,
)


def compute_prevalence(state: np.ndarray) -> float:
    """Compute overall infection prevalence."""
    total_pop = 0.0
    total_infected = 0.0

    for a in range(N_AGES):
        for i in range(N_IMMUNITY):
            total_pop += state[idx_S(a, i)]
            for m in range(N_MOI):
                early = state[idx_I_Early(a, i, m)]
                late = state[idx_I_Late(a, i, m)]
                total_pop += early + late
                total_infected += early + late

    return total_infected / total_pop if total_pop > 0 else 0.0


def compute_prevalence_by_age(state: np.ndarray) -> np.ndarray:
    """Compute true infection prevalence by age group."""
    prev = np.zeros(N_AGES)

    for a in range(N_AGES):
        age_pop = 0.0
        age_infected = 0.0

        for i in range(N_IMMUNITY):
            age_pop += state[idx_S(a, i)]
            for m in range(N_MOI):
                early = state[idx_I_Early(a, i, m)]
                late = state[idx_I_Late(a, i, m)]
                age_pop += early + late
                age_infected += early + late

        prev[a] = age_infected / age_pop if age_pop > 0 else 0.0

    return prev


def compute_detected_prevalence(state: np.ndarray, params) -> float:
    """
    Compute detected prevalence (RDT/microscopy positive).

    Detection varies by stage and immunity level.
    Early stage: higher parasite density = higher detection
    Late stage: lower parasite density = lower detection
    """
    total_pop = 0.0
    total_detected = 0.0

    for a in range(N_AGES):
        for i in range(N_IMMUNITY):
            total_pop += state[idx_S(a, i)]
            for m in range(N_MOI):
                early = state[idx_I_Early(a, i, m)]
                late = state[idx_I_Late(a, i, m)]
                total_pop += early + late

                moi_mult = params.moi_mult[m]

                # Detection probability by stage and immunity
                detect_early = min(params.detection_early[i] * moi_mult, 1.0)
                detect_late = min(params.detection_late[i] * moi_mult, 1.0)

                total_detected += early * detect_early + late * detect_late

    return total_detected / total_pop if total_pop > 0 else 0.0


def compute_detected_prevalence_by_age(state: np.ndarray, params) -> np.ndarray:
    """Compute detected (RDT+) prevalence by age group."""
    prev = np.zeros(N_AGES)

    for a in range(N_AGES):
        age_pop = 0.0
        age_detected = 0.0

        for i in range(N_IMMUNITY):
            age_pop += state[idx_S(a, i)]
            for m in range(N_MOI):
                early = state[idx_I_Early(a, i, m)]
                late = state[idx_I_Late(a, i, m)]
                age_pop += early + late

                moi_mult = params.moi_mult[m]
                detect_early = min(params.detection_early[i] * moi_mult, 1.0)
                detect_late = min(params.detection_late[i] * moi_mult, 1.0)

                age_detected += early * detect_early + late * detect_late

        prev[a] = age_detected / age_pop if age_pop > 0 else 0.0

    return prev


def compute_clinical_incidence(
    state: np.ndarray, params, dt: float = 1.0
) -> float:
    """
    Estimate clinical incidence rate (cases per 1000 per year).

    Clinical probability depends on stage, immunity, and age.
    Early stage: higher clinical probability
    Late stage: lower clinical probability
    """
    total_pop = 0.0
    clinical_count = 0.0

    for a in range(N_AGES):
        for i in range(N_IMMUNITY):
            s_val = state[idx_S(a, i)]
            total_pop += s_val

            for m in range(N_MOI):
                early = state[idx_I_Early(a, i, m)]
                late = state[idx_I_Late(a, i, m)]
                total_pop += early + late

                age_mult = params.age_clinical_mult[a]
                moi_mult = params.moi_mult[m]

                # Clinical probability by stage and immunity
                clin_early = min(params.clinical_prob_early[i] * age_mult * moi_mult, 1.0)
                clin_late = min(params.clinical_prob_late[i] * age_mult * moi_mult, 1.0)

                # Weighted clinical count
                clinical_count += early * clin_early + late * clin_late

    if total_pop > 0:
        # Clinical prevalence * some conversion to incidence rate
        # This is approximate - true incidence would need FOI tracking
        clinical_prev = clinical_count / total_pop
        # Estimate incidence from prevalence and duration
        avg_duration = 1.0 / params.base_clearance_rate
        return clinical_prev / avg_duration * 1000 * 365
    return 0.0


def compute_clinical_incidence_by_age(
    state: np.ndarray, params, dt: float = 1.0
) -> np.ndarray:
    """
    Estimate clinical incidence rate by age group (cases per 1000 per year).
    """
    incidence = np.zeros(N_AGES)

    for a in range(N_AGES):
        age_pop = 0.0
        age_clinical = 0.0

        for i in range(N_IMMUNITY):
            age_pop += state[idx_S(a, i)]

            for m in range(N_MOI):
                early = state[idx_I_Early(a, i, m)]
                late = state[idx_I_Late(a, i, m)]
                age_pop += early + late

                age_mult = params.age_clinical_mult[a]
                moi_mult = params.moi_mult[m]

                clin_early = min(params.clinical_prob_early[i] * age_mult * moi_mult, 1.0)
                clin_late = min(params.clinical_prob_late[i] * age_mult * moi_mult, 1.0)

                age_clinical += early * clin_early + late * clin_late

        if age_pop > 0:
            clinical_prev = age_clinical / age_pop
            avg_duration = 1.0 / params.base_clearance_rate
            incidence[a] = clinical_prev / avg_duration * 1000 * 365

    return incidence


def compute_eir(state: np.ndarray, params) -> float:
    """
    Compute Entomological Inoculation Rate (infectious bites per person per day).
    """
    # Get human population
    total_pop = 0.0
    for a in range(N_AGES):
        for i in range(N_IMMUNITY):
            total_pop += state[idx_S(a, i)]
            for m in range(N_MOI):
                total_pop += state[idx_I_Early(a, i, m)] + state[idx_I_Late(a, i, m)]

    if total_pop == 0:
        return 0.0

    # Get vector populations
    V_S = state[IDX_V_S]
    V_E = state[IDX_V_E]
    V_I = state[IDX_V_I]

    adult_vectors = V_S + V_E + V_I
    if adult_vectors == 0:
        return 0.0

    # EIR = biting rate * vectors/human * infectious fraction
    infectious_frac = V_I / adult_vectors
    return params.biting_rate * adult_vectors / total_pop * infectious_frac


def compute_annual_eir(eir_daily: np.ndarray) -> float:
    """Convert daily EIR time series to annual EIR."""
    return np.sum(eir_daily)


def compute_moi_distribution(state: np.ndarray) -> np.ndarray:
    """
    Compute distribution of multiplicity of infection among infected individuals.

    Returns array of shape (N_MOI,) with fraction in each MOI bin.
    """
    moi_counts = np.zeros(N_MOI)

    for a in range(N_AGES):
        for i in range(N_IMMUNITY):
            for m in range(N_MOI):
                moi_counts[m] += state[idx_I_Early(a, i, m)] + state[idx_I_Late(a, i, m)]

    total = np.sum(moi_counts)
    return moi_counts / total if total > 0 else moi_counts


def compute_immunity_distribution(state: np.ndarray) -> np.ndarray:
    """
    Compute distribution of immunity levels in population.

    Returns array of shape (N_IMMUNITY,) with fraction in each level.
    """
    imm_counts = np.zeros(N_IMMUNITY)

    for a in range(N_AGES):
        for i in range(N_IMMUNITY):
            imm_counts[i] += state[idx_S(a, i)]
            for m in range(N_MOI):
                imm_counts[i] += state[idx_I_Early(a, i, m)] + state[idx_I_Late(a, i, m)]

    total = np.sum(imm_counts)
    return imm_counts / total if total > 0 else imm_counts


def compute_early_stage_fraction(state: np.ndarray) -> float:
    """
    Compute fraction of infections that are in early stage.
    """
    total_early = 0.0
    total_late = 0.0

    for a in range(N_AGES):
        for i in range(N_IMMUNITY):
            for m in range(N_MOI):
                total_early += state[idx_I_Early(a, i, m)]
                total_late += state[idx_I_Late(a, i, m)]

    total = total_early + total_late
    return total_early / total if total > 0 else 0.0


def compute_vectorial_capacity(state: np.ndarray, params) -> float:
    """
    Compute vectorial capacity (C).

    C = m * a^2 * p^n / (-ln(p))

    where:
    - m = vector/human ratio
    - a = biting rate
    - p = daily survival probability
    - n = EIP in days
    """
    # Get populations
    total_pop = 0.0
    for a in range(N_AGES):
        for i in range(N_IMMUNITY):
            total_pop += state[idx_S(a, i)]
            for m in range(N_MOI):
                total_pop += state[idx_I_Early(a, i, m)] + state[idx_I_Late(a, i, m)]

    V_S = state[IDX_V_S]
    V_E = state[IDX_V_E]
    V_I = state[IDX_V_I]
    adult_vectors = V_S + V_E + V_I

    if total_pop == 0 or adult_vectors == 0:
        return 0.0

    m_ratio = adult_vectors / total_pop
    a_rate = params.biting_rate
    p_survival = 1.0 - params.vector_mortality
    n_eip = params.eip_days

    if p_survival <= 0 or p_survival >= 1:
        return 0.0

    return m_ratio * a_rate**2 * (p_survival**n_eip) / (-np.log(p_survival))


def summarize_state(state: np.ndarray, params) -> Dict[str, float]:
    """
    Compute comprehensive summary of model state.
    """
    prev_by_age = compute_prevalence_by_age(state)
    detected_by_age = compute_detected_prevalence_by_age(state, params)
    incidence_by_age = compute_clinical_incidence_by_age(state, params)

    return {
        # True prevalence
        "prevalence": compute_prevalence(state),
        "prevalence_u5": prev_by_age[0],
        "prevalence_5_15": prev_by_age[1],
        "prevalence_15_50": prev_by_age[2],
        "prevalence_50plus": prev_by_age[3],
        # Detected prevalence (RDT+)
        "detected_prevalence": compute_detected_prevalence(state, params),
        "detected_prevalence_u5": detected_by_age[0],
        "detected_prevalence_5_15": detected_by_age[1],
        "detected_prevalence_15_50": detected_by_age[2],
        "detected_prevalence_50plus": detected_by_age[3],
        # Clinical incidence (per 1000/yr)
        "clinical_incidence": compute_clinical_incidence(state, params),
        "clinical_incidence_u5": incidence_by_age[0],
        "clinical_incidence_5_15": incidence_by_age[1],
        "clinical_incidence_15_50": incidence_by_age[2],
        "clinical_incidence_50plus": incidence_by_age[3],
        # Transmission
        "eir_daily": compute_eir(state, params),
        # Stage distribution
        "early_stage_fraction": compute_early_stage_fraction(state),
        # MOI distribution
        "moi_1_frac": compute_moi_distribution(state)[0],
        "moi_2_frac": compute_moi_distribution(state)[1],
        "moi_3plus_frac": compute_moi_distribution(state)[2],
        # Immunity distribution
        "immunity_low_frac": compute_immunity_distribution(state)[0],
        "immunity_med_frac": compute_immunity_distribution(state)[1],
        "immunity_high_frac": compute_immunity_distribution(state)[2],
        # Vector metrics
        "vectorial_capacity": compute_vectorial_capacity(state, params),
        "vector_infectious": state[IDX_V_I],
        "vector_total_adult": state[IDX_V_S] + state[IDX_V_E] + state[IDX_V_I],
        "vector_larvae": state[IDX_V_L],
    }
