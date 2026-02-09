"""
DEPRECATED: Re-export shim. The actual implementation lives in deprecated/dynamics.py.

Use dynamics_jax_vectorized.py for the active JAX-based dynamics instead.
"""
from .deprecated.dynamics import (
    N_AGES, N_IMMUNITY, N_MOI, N_HUMAN, N_VECTOR, N_TOTAL,
    IDX_V_L, IDX_V_S, IDX_V_E, IDX_V_I,
    idx_S, idx_I_Early, idx_I_Late,
    compute_derivatives, initialize_state,
)

__all__ = [
    "N_AGES", "N_IMMUNITY", "N_MOI", "N_HUMAN", "N_VECTOR", "N_TOTAL",
    "IDX_V_L", "IDX_V_S", "IDX_V_E", "IDX_V_I",
    "idx_S", "idx_I_Early", "idx_I_Late",
    "compute_derivatives", "initialize_state",
]
