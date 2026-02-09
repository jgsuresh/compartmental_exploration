"""
DEPRECATED: Re-export shim. The actual implementation lives in deprecated/outputs.py.

Use dynamics_jax_vectorized.py for the active JAX-based output functions instead.
"""
from .deprecated.outputs import (
    compute_prevalence,
    compute_prevalence_by_age,
    compute_detected_prevalence,
    compute_detected_prevalence_by_age,
    compute_clinical_incidence,
    compute_clinical_incidence_by_age,
    compute_eir,
    compute_annual_eir,
    compute_moi_distribution,
    compute_immunity_distribution,
    compute_early_stage_fraction,
    compute_vectorial_capacity,
    summarize_state,
)

__all__ = [
    "compute_prevalence",
    "compute_prevalence_by_age",
    "compute_detected_prevalence",
    "compute_detected_prevalence_by_age",
    "compute_clinical_incidence",
    "compute_clinical_incidence_by_age",
    "compute_eir",
    "compute_annual_eir",
    "compute_moi_distribution",
    "compute_immunity_distribution",
    "compute_early_stage_fraction",
    "compute_vectorial_capacity",
    "summarize_state",
]
