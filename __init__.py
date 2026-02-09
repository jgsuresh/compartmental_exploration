"""
Compartmental Malaria Model

A reduced compartmental model approximating EMOD malaria dynamics
for fast intervention analysis.

88 compartments total:
- 84 human: 4 ages x 3 immunity x (1 S + 3 I_A MOI + 3 I_C MOI)
- 4 vector: V_L (larvae), V_S (susceptible), V_E (exposed), V_I (infectious)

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

from .model import CompartmentalMalariaModel
from .parameters import Parameters
from .interventions import ITN, IRS, Treatment, Vaccine, SMC
from .calibration import (
    Calibrator,
    CALIBRATION_PARAMS,
    EMODCalibrationTargets,
    run_full_calibration_pipeline,
)
from .emod_interface import (
    EMODMalariaParameters,
    SEASONALITY_PROFILES,
)
from .outputs import (
    compute_prevalence,
    compute_prevalence_by_age,
    compute_detected_prevalence,
    compute_detected_prevalence_by_age,
    compute_clinical_incidence,
    compute_clinical_incidence_by_age,
    compute_eir,
    compute_moi_distribution,
    summarize_state,
)

# JAX-accelerated components (optional, requires jax package)
try:
    from .model_jax import (
        CompartmentalMalariaModelJAX,
        run_scenarios_batch,
        run_scenarios_sequential,
        benchmark_jax_vs_scipy,
    )
    from .calibration import (
        CalibratorJAX,
        run_calibration_jax,
    )
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False
    CompartmentalMalariaModelJAX = None
    CalibratorJAX = None
    run_calibration_jax = None
    run_scenarios_batch = None
    run_scenarios_sequential = None
    benchmark_jax_vs_scipy = None

__all__ = [
    # Model
    "CompartmentalMalariaModel",
    "Parameters",
    # Interventions
    "ITN",
    "IRS",
    "Treatment",
    "Vaccine",
    "SMC",
    # Calibration
    "Calibrator",
    "CALIBRATION_PARAMS",
    "EMODCalibrationTargets",
    "EMODMalariaParameters",
    "SEASONALITY_PROFILES",
    "run_full_calibration_pipeline",
    # Outputs
    "compute_prevalence",
    "compute_prevalence_by_age",
    "compute_detected_prevalence",
    "compute_detected_prevalence_by_age",
    "compute_clinical_incidence",
    "compute_clinical_incidence_by_age",
    "compute_eir",
    "compute_moi_distribution",
    "summarize_state",
    # JAX-accelerated (optional)
    "JAX_AVAILABLE",
    "CompartmentalMalariaModelJAX",
    "CalibratorJAX",
    "run_calibration_jax",
    "run_scenarios_batch",
    "run_scenarios_sequential",
    "benchmark_jax_vs_scipy",
]
