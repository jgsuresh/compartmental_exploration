"""
DEPRECATED: This module is a re-export shim.

Shared infrastructure (JAXParams, constants, etc.) now lives in core_jax.py.
Deprecated loop-based dynamics live in deprecated/dynamics_jax.py.

This file re-exports from core_jax for any callers that haven't been updated yet.
"""

# Re-export everything from core_jax
from .core_jax import (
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

# Re-export deprecated functions from deprecated.dynamics_jax
from .deprecated.dynamics_jax import (
    compute_derivatives_jax,
    run_model_jax,
    run_model_jax_jit,
    run_model_batch,
    compute_prevalence_jax,
    compute_prevalence_by_age_jax,
)
