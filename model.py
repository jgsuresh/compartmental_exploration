"""
DEPRECATED: Re-export shim. The actual implementation lives in deprecated/model.py.

Use model_jax.py for the active JAX backend instead.
"""
from .deprecated.model import CompartmentalMalariaModel

__all__ = ["CompartmentalMalariaModel"]
