"""
Compartmental Malaria Model

A reduced compartmental model approximating EMOD malaria dynamics
for fast intervention analysis.

State vector size depends on n_immunity (default=5):
- Human: 4 ages x n_immunity x (1 S + 3 I_Early MOI + 3 I_Late MOI)
  Default: 4 * 5 * 7 = 140 compartments
- Vector: V_L (larvae), V_S (susceptible), V_E (exposed), V_I (infectious)
  Total default: 144 compartments

CALIBRATION WORKFLOW:
--------------------
The compartmental model is fit to match EMOD's EMERGENT BEHAVIOR, not through
direct parameter mapping. The workflow:

1. Run EMOD with your parameters -> produces calibration targets:
   - Prevalence by age at various EIR levels
   - EIR-prevalence and EIR-incidence relationships
   - Immunity buildup patterns
   - Intervention effect sizes (ITN, IRS)

2. Optimize compartmental parameters to match these targets:
   python -m compartmental_exploration.calibration_pipeline full \\
       --emod-params your_emod_config.json

3. Use calibrated_parameters.json with the compartmental model

4. When EMOD parameters change -> rerun calibration to update fit
"""

from .parameters import Parameters
from .interventions import ITN, IRS, Treatment, Vaccine, SMC
from .emod_interface import (
    EMODMalariaParameters,
    SEASONALITY_PROFILES,
)

# Primary model: JAX backend
from .model_jax import (
    CompartmentalMalariaModelJAX,
    params_to_jax,
    run_scenarios_batch,
    run_scenarios_sequential,
    benchmark_jax_vs_scipy,
)
# Alias for convenience
CompartmentalMalariaModel = CompartmentalMalariaModelJAX

# Deprecated scipy model still importable under explicit name
from .model import CompartmentalMalariaModel as CompartmentalMalariaModelScipy

# Output functions from JAX vectorized dynamics
from .dynamics_jax_vectorized import (
    compute_prevalence_vectorized,
    compute_prevalence_by_age_vectorized,
    compute_detected_prevalence_by_age_vectorized,
    compute_immunity_distribution_by_age_vectorized,
    compute_mean_immunity_by_age_vectorized,
)

# Calibration
from .calibration import (
    Calibrator,
    CalibratorJAX,
    CALIBRATION_PARAMS,
    EMODCalibrationTargets,
    run_full_calibration_pipeline,
    run_calibration_jax,
)

__all__ = [
    # Model
    "CompartmentalMalariaModel",
    "CompartmentalMalariaModelJAX",
    "CompartmentalMalariaModelScipy",
    "Parameters",
    "params_to_jax",
    # Interventions
    "ITN",
    "IRS",
    "Treatment",
    "Vaccine",
    "SMC",
    # Calibration
    "Calibrator",
    "CalibratorJAX",
    "CALIBRATION_PARAMS",
    "EMODCalibrationTargets",
    "EMODMalariaParameters",
    "SEASONALITY_PROFILES",
    "run_full_calibration_pipeline",
    "run_calibration_jax",
    # Output functions (JAX)
    "compute_prevalence_vectorized",
    "compute_prevalence_by_age_vectorized",
    "compute_detected_prevalence_by_age_vectorized",
    "compute_immunity_distribution_by_age_vectorized",
    "compute_mean_immunity_by_age_vectorized",
    # Scenario runners
    "run_scenarios_batch",
    "run_scenarios_sequential",
    "benchmark_jax_vs_scipy",
]
