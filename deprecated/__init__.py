"""
Deprecated modules for compartmental malaria model.

These modules use the legacy numpy/numba backend (N_IMMUNITY=3 fixed) or
the loop-based JAX backend. They are superseded by:
  - core_jax.py (shared JAX infrastructure)
  - dynamics_jax_vectorized.py (vectorized JAX dynamics)
  - model_jax.py (JAX model class)
  - calibration_autodiff.py (autodiff calibration)
"""
