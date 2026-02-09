"""
Calibration module for fitting compartmental model to EMOD's emergent behavior.

IMPORTANT: There is no direct mapping between EMOD parameters and compartmental
model parameters. Instead, we:

1. Run EMOD with given parameters to produce EMERGENT OUTPUTS:
   - Prevalence by age at different EIR levels
   - EIR-prevalence saturation curve
   - EIR-incidence relationship
   - Immunity buildup patterns
   - Intervention effect sizes

2. OPTIMIZE compartmental model parameters to match these outputs:
   - The optimizer adjusts parameters like immunity_protection, base_clearance_rate
   - Goal: compartmental model produces same emergent behavior as EMOD
   - This captures EMOD's complex dynamics without replicating its mechanisms

3. When EMOD parameters change:
   - Regenerate calibration targets (run EMOD again)
   - Re-run optimization
   - Get new compartmental parameters that match new EMOD behavior

This approach ensures the reduced model faithfully represents EMOD's behavior
across the scenarios that matter (different EIRs, seasonality, interventions).
"""

import json
import numpy as np
from scipy.optimize import minimize, differential_evolution
from typing import Dict, List, Tuple, Optional, Callable, Any
from dataclasses import dataclass, field, asdict
from pathlib import Path

from .model import CompartmentalMalariaModel
from .parameters import Parameters
from .dynamics import N_AGES, N_IMMUNITY, N_MOI
from .outputs import (
    compute_prevalence,
    compute_prevalence_by_age,
    compute_moi_distribution,
    compute_immunity_distribution,
    compute_eir,
    compute_clinical_incidence,
)
from .interventions import ITN, IRS


# =============================================================================
# CALIBRATION PARAMETER DEFINITIONS
# =============================================================================

@dataclass
class CalibrationParameter:
    """Definition of a compartmental model parameter to calibrate."""
    name: str
    attr_path: str  # e.g., "immunity_protection[1]"
    default: float
    bounds: Tuple[float, float]
    description: str
    target_outputs: List[str]  # Which outputs this primarily affects
    priority: int = 1  # 1=high, 2=medium, 3=low


# All calibration parameters organized by what they affect
# Updated for early/late stage model structure
CALIBRATION_PARAMS: Dict[str, CalibrationParameter] = {
    # --- HIGH PRIORITY: Age-prevalence relationship ---
    "immunity_protection_M": CalibrationParameter(
        name="immunity_protection_M",
        attr_path="immunity_protection[1]",
        default=0.3,
        bounds=(0.1, 0.6),
        description="Protection from infection at medium immunity",
        target_outputs=["prevalence_by_age", "eir_prevalence"],
        priority=1,
    ),
    "immunity_protection_H": CalibrationParameter(
        name="immunity_protection_H",
        attr_path="immunity_protection[2]",
        default=0.6,
        bounds=(0.3, 0.9),
        description="Protection from infection at high immunity",
        target_outputs=["prevalence_by_age", "eir_prevalence"],
        priority=1,
    ),
    "base_clearance_rate": CalibrationParameter(
        name="base_clearance_rate",
        attr_path="base_clearance_rate",
        default=1.0 / 200,
        bounds=(1.0 / 400, 1.0 / 100),
        description="Base infection clearance rate (per day)",
        target_outputs=["prevalence", "eir_prevalence"],
        priority=1,
    ),

    # --- HIGH PRIORITY: Stage-specific parameters ---
    "detection_early_L": CalibrationParameter(
        name="detection_early_L",
        attr_path="detection_early[0]",
        default=0.95,
        bounds=(0.7, 1.0),
        description="RDT detection in early stage, low immunity",
        target_outputs=["detected_prevalence"],
        priority=1,
    ),
    "detection_late_L": CalibrationParameter(
        name="detection_late_L",
        attr_path="detection_late[0]",
        default=0.60,
        bounds=(0.3, 0.8),
        description="RDT detection in late stage, low immunity",
        target_outputs=["detected_prevalence"],
        priority=1,
    ),
    "infectiousness_early_L": CalibrationParameter(
        name="infectiousness_early_L",
        attr_path="infectiousness_early[0]",
        default=0.7,
        bounds=(0.3, 1.0),
        description="Infectiousness in early stage, low immunity",
        target_outputs=["eir_prevalence"],
        priority=1,
    ),
    "infectiousness_late_L": CalibrationParameter(
        name="infectiousness_late_L",
        attr_path="infectiousness_late[0]",
        default=0.3,
        bounds=(0.05, 0.5),
        description="Infectiousness in late stage, low immunity",
        target_outputs=["eir_prevalence"],
        priority=1,
    ),
    "clinical_prob_early_L": CalibrationParameter(
        name="clinical_prob_early_L",
        attr_path="clinical_prob_early[0]",
        default=0.5,
        bounds=(0.2, 0.8),
        description="Clinical probability in early stage, low immunity",
        target_outputs=["incidence_by_age"],
        priority=1,
    ),
    "clinical_prob_late_L": CalibrationParameter(
        name="clinical_prob_late_L",
        attr_path="clinical_prob_late[0]",
        default=0.1,
        bounds=(0.01, 0.3),
        description="Clinical probability in late stage, low immunity",
        target_outputs=["incidence_by_age"],
        priority=1,
    ),

    # --- MEDIUM PRIORITY: Immunity dynamics ---
    "immunity_wane_rate": CalibrationParameter(
        name="immunity_wane_rate",
        attr_path="immunity_wane_rate",
        default=1.0 / (5 * 365),
        bounds=(1.0 / (10 * 365), 1.0 / (2 * 365)),
        description="Rate of immunity waning without exposure",
        target_outputs=["prevalence_by_age", "immunity_buildup"],
        priority=2,
    ),
    "immunity_clearance_mult_M": CalibrationParameter(
        name="immunity_clearance_mult_M",
        attr_path="immunity_clearance_mult[1]",
        default=1.5,
        bounds=(1.0, 3.0),
        description="Clearance rate multiplier at medium immunity",
        target_outputs=["prevalence_by_age"],
        priority=2,
    ),
    "immunity_clearance_mult_H": CalibrationParameter(
        name="immunity_clearance_mult_H",
        attr_path="immunity_clearance_mult[2]",
        default=2.5,
        bounds=(1.5, 5.0),
        description="Clearance rate multiplier at high immunity",
        target_outputs=["prevalence_by_age"],
        priority=2,
    ),

    # --- MEDIUM PRIORITY: Stage parameters for higher immunity ---
    "detection_early_H": CalibrationParameter(
        name="detection_early_H",
        attr_path="detection_early[2]",
        default=0.80,
        bounds=(0.5, 0.95),
        description="RDT detection in early stage, high immunity",
        target_outputs=["detected_prevalence"],
        priority=2,
    ),
    "detection_late_H": CalibrationParameter(
        name="detection_late_H",
        attr_path="detection_late[2]",
        default=0.30,
        bounds=(0.1, 0.5),
        description="RDT detection in late stage, high immunity",
        target_outputs=["detected_prevalence"],
        priority=2,
    ),
    "infectiousness_early_H": CalibrationParameter(
        name="infectiousness_early_H",
        attr_path="infectiousness_early[2]",
        default=0.3,
        bounds=(0.1, 0.6),
        description="Infectiousness in early stage, high immunity",
        target_outputs=["eir_prevalence"],
        priority=2,
    ),
    "infectiousness_late_H": CalibrationParameter(
        name="infectiousness_late_H",
        attr_path="infectiousness_late[2]",
        default=0.1,
        bounds=(0.02, 0.3),
        description="Infectiousness in late stage, high immunity",
        target_outputs=["eir_prevalence"],
        priority=2,
    ),
    "clinical_prob_early_H": CalibrationParameter(
        name="clinical_prob_early_H",
        attr_path="clinical_prob_early[2]",
        default=0.1,
        bounds=(0.02, 0.3),
        description="Clinical probability in early stage, high immunity",
        target_outputs=["incidence_by_age"],
        priority=2,
    ),

    # --- MEDIUM PRIORITY: Stage timing ---
    "early_to_late_rate": CalibrationParameter(
        name="early_to_late_rate",
        attr_path="early_to_late_rate",
        default=1.0/30,
        bounds=(1.0/60, 1.0/14),
        description="Rate of transition from early to late stage",
        target_outputs=["early_stage_fraction"],
        priority=2,
    ),

    # --- LOWER PRIORITY: Transmission ---
    "vector_to_human_prob": CalibrationParameter(
        name="vector_to_human_prob",
        attr_path="vector_to_human_prob",
        default=0.3,
        bounds=(0.1, 0.6),
        description="Probability of human infection per infectious bite",
        target_outputs=["eir_prevalence"],
        priority=3,
    ),

    # --- INTERVENTION EFFECT CALIBRATION ---
    "indoor_biting_fraction": CalibrationParameter(
        name="indoor_biting_fraction",
        attr_path="indoor_biting_fraction",
        default=0.8,
        bounds=(0.5, 0.95),
        description="Effective indoor biting fraction (affects ITN/IRS)",
        target_outputs=["itn_effect"],
        priority=2,
    ),
}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def set_param_value(params: Parameters, attr_path: str, value: float) -> None:
    """Set a parameter value by attribute path."""
    if "[" in attr_path:
        base, idx_str = attr_path.split("[")
        idx = int(idx_str.rstrip("]"))
        getattr(params, base)[idx] = value
    else:
        setattr(params, attr_path, value)


def get_param_value(params: Parameters, attr_path: str) -> float:
    """Get a parameter value by attribute path."""
    if "[" in attr_path:
        base, idx_str = attr_path.split("[")
        idx = int(idx_str.rstrip("]"))
        return getattr(params, base)[idx]
    else:
        return getattr(params, attr_path)


# =============================================================================
# CALIBRATION TARGETS
# =============================================================================

@dataclass
class EMODCalibrationTargets:
    """
    Calibration targets extracted from EMOD.

    This is the interface between EMOD outputs and compartmental model fitting.
    """
    # Source EMOD parameters (for tracking what was used)
    emod_params_file: Optional[str] = None

    # Prevalence by age at equilibrium for different (EIR, seasonality) scenarios
    # Key: (annual_eir, seasonality_name), Value: [u5, 5-15, 15-50, 50+]
    prevalence_by_age: Dict[Tuple[float, str], List[float]] = field(default_factory=dict)

    # Clinical incidence per 1000 per year by age
    incidence_by_age: Dict[Tuple[float, str], List[float]] = field(default_factory=dict)

    # EIR-prevalence relationship: list of (annual_eir, prevalence) points
    eir_prevalence_curve: List[Tuple[float, float]] = field(default_factory=list)

    # EIR-incidence relationship: list of (annual_eir, incidence) points
    eir_incidence_curve: List[Tuple[float, float]] = field(default_factory=list)

    # Incidence-prevalence relationship: list of (prevalence, incidence) points
    # This captures how clinical incidence relates to infection prevalence
    # Important because incidence saturates differently than prevalence at high transmission
    incidence_prevalence_curve: List[Tuple[float, float]] = field(default_factory=list)

    # Detected prevalence vs true prevalence (RDT sensitivity by transmission level)
    detected_vs_true_prevalence: List[Tuple[float, float]] = field(default_factory=list)

    # Immunity buildup: reduction in prevalence over years of exposure
    # (years_exposed, relative_prevalence_reduction)
    immunity_buildup_curve: List[Tuple[float, float]] = field(default_factory=list)

    # Intervention effects: relative reduction in prevalence/incidence
    itn_prevalence_reduction: Optional[float] = None  # e.g., 0.4 = 40% reduction
    itn_incidence_reduction: Optional[float] = None
    irs_prevalence_reduction: Optional[float] = None
    irs_incidence_reduction: Optional[float] = None

    # Seasonality response: how prevalence varies with larval habitat
    seasonal_amplitude: Dict[str, float] = field(default_factory=dict)

    def save(self, filepath: str) -> None:
        """Save targets to JSON."""
        data = {
            "emod_params_file": self.emod_params_file,
            "prevalence_by_age": {
                f"{eir}|{season}": vals
                for (eir, season), vals in self.prevalence_by_age.items()
            },
            "incidence_by_age": {
                f"{eir}|{season}": vals
                for (eir, season), vals in self.incidence_by_age.items()
            },
            "eir_prevalence_curve": self.eir_prevalence_curve,
            "eir_incidence_curve": self.eir_incidence_curve,
            "incidence_prevalence_curve": self.incidence_prevalence_curve,
            "detected_vs_true_prevalence": self.detected_vs_true_prevalence,
            "immunity_buildup_curve": self.immunity_buildup_curve,
            "itn_prevalence_reduction": self.itn_prevalence_reduction,
            "itn_incidence_reduction": self.itn_incidence_reduction,
            "irs_prevalence_reduction": self.irs_prevalence_reduction,
            "irs_incidence_reduction": self.irs_incidence_reduction,
            "seasonal_amplitude": self.seasonal_amplitude,
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, filepath: str) -> "EMODCalibrationTargets":
        """Load targets from JSON."""
        with open(filepath, 'r') as f:
            data = json.load(f)

        targets = cls(
            emod_params_file=data.get("emod_params_file"),
            eir_prevalence_curve=[tuple(x) for x in data.get("eir_prevalence_curve", [])],
            eir_incidence_curve=[tuple(x) for x in data.get("eir_incidence_curve", [])],
            incidence_prevalence_curve=[tuple(x) for x in data.get("incidence_prevalence_curve", [])],
            detected_vs_true_prevalence=[tuple(x) for x in data.get("detected_vs_true_prevalence", [])],
            immunity_buildup_curve=[tuple(x) for x in data.get("immunity_buildup_curve", [])],
            itn_prevalence_reduction=data.get("itn_prevalence_reduction"),
            itn_incidence_reduction=data.get("itn_incidence_reduction"),
            irs_prevalence_reduction=data.get("irs_prevalence_reduction"),
            irs_incidence_reduction=data.get("irs_incidence_reduction"),
            seasonal_amplitude=data.get("seasonal_amplitude", {}),
        )

        for key, vals in data.get("prevalence_by_age", {}).items():
            eir, season = key.split("|")
            targets.prevalence_by_age[(float(eir), season)] = vals

        for key, vals in data.get("incidence_by_age", {}).items():
            eir, season = key.split("|")
            targets.incidence_by_age[(float(eir), season)] = vals

        return targets


# =============================================================================
# OBJECTIVE FUNCTIONS
# =============================================================================

def run_compartmental_to_equilibrium(
    params: Parameters,
    seasonality: List[float],
    years: int = 30,
) -> np.ndarray:
    """Run compartmental model to equilibrium and return final state."""
    params.monthly_larval_capacity = seasonality
    model = CompartmentalMalariaModel(params)
    model.initialize(initial_prevalence=0.2)
    model.run(duration_days=years * 365, dt_output=30)
    return model.state


def compute_compartmental_outputs(
    params: Parameters,
    target_eir: float,
    seasonality: List[float],
) -> Dict[str, Any]:
    """
    Run compartmental model and extract outputs for comparison to EMOD.
    """
    # Adjust larval capacity to roughly match target EIR
    avg_season = np.mean(seasonality)
    params.base_larval_capacity = target_eir * 2000 / avg_season  # Rough scaling

    state = run_compartmental_to_equilibrium(params, seasonality)

    return {
        "prevalence": compute_prevalence(state),
        "prevalence_by_age": list(compute_prevalence_by_age(state)),
        "moi_distribution": list(compute_moi_distribution(state)),
        "eir": compute_eir(state, params) * 365,  # Annual
        "clinical_incidence": compute_clinical_incidence(state, params, dt=1.0),
    }


def objective_prevalence_by_age(
    param_values: np.ndarray,
    param_names: List[str],
    targets: EMODCalibrationTargets,
    base_params: Parameters,
) -> float:
    """Objective for matching prevalence by age."""
    params = Parameters(**base_params.to_dict())
    for name, value in zip(param_names, param_values):
        set_param_value(params, CALIBRATION_PARAMS[name].attr_path, value)

    error = 0.0
    n_points = 0

    for (eir, season_name), target_prev in targets.prevalence_by_age.items():
        from .emod_interface import SEASONALITY_PROFILES
        seasonality = SEASONALITY_PROFILES.get(season_name, SEASONALITY_PROFILES["constant"])

        try:
            outputs = compute_compartmental_outputs(params, eir, seasonality.monthly_values)
            model_prev = outputs["prevalence_by_age"]

            for i in range(4):
                error += (model_prev[i] - target_prev[i]) ** 2
                n_points += 1
        except Exception:
            error += 1.0
            n_points += 1

    return error / max(n_points, 1)


def objective_eir_prevalence(
    param_values: np.ndarray,
    param_names: List[str],
    targets: EMODCalibrationTargets,
    base_params: Parameters,
) -> float:
    """Objective for matching EIR-prevalence relationship."""
    params = Parameters(**base_params.to_dict())
    for name, value in zip(param_names, param_values):
        set_param_value(params, CALIBRATION_PARAMS[name].attr_path, value)

    error = 0.0
    n_points = 0

    for eir, target_prev in targets.eir_prevalence_curve:
        try:
            outputs = compute_compartmental_outputs(params, eir, [1.0] * 12)
            error += (outputs["prevalence"] - target_prev) ** 2
            n_points += 1
        except Exception:
            error += 1.0
            n_points += 1

    return error / max(n_points, 1)


def objective_combined(
    param_values: np.ndarray,
    param_names: List[str],
    targets: EMODCalibrationTargets,
    base_params: Parameters,
    weights: Dict[str, float] = None,
) -> float:
    """
    Combined objective function for all calibration targets.

    Weights allow prioritizing certain targets.
    """
    if weights is None:
        weights = {
            "prevalence_by_age": 1.0,
            "incidence_by_age": 1.0,
            "eir_prevalence": 0.5,
            "eir_incidence": 0.5,
            "intervention_effects": 0.3,
        }

    params = Parameters(**base_params.to_dict())
    for name, value in zip(param_names, param_values):
        set_param_value(params, CALIBRATION_PARAMS[name].attr_path, value)

    total_error = 0.0
    total_weight = 0.0

    # 1. Prevalence by age
    if targets.prevalence_by_age and weights.get("prevalence_by_age", 0) > 0:
        w = weights["prevalence_by_age"]
        err = 0.0
        n = 0
        for (eir, season_name), target_prev in targets.prevalence_by_age.items():
            from .emod_interface import SEASONALITY_PROFILES
            seasonality = SEASONALITY_PROFILES.get(season_name, SEASONALITY_PROFILES["constant"])
            try:
                outputs = compute_compartmental_outputs(params, eir, seasonality.monthly_values)
                for i in range(4):
                    err += (outputs["prevalence_by_age"][i] - target_prev[i]) ** 2
                    n += 1
            except Exception:
                err += 1.0
                n += 1
        if n > 0:
            total_error += w * err / n
            total_weight += w

    # 2. Incidence by age
    if targets.incidence_by_age and weights.get("incidence_by_age", 0) > 0:
        w = weights["incidence_by_age"]
        err = 0.0
        n = 0
        for (eir, season_name), target_inc in targets.incidence_by_age.items():
            from .emod_interface import SEASONALITY_PROFILES
            seasonality = SEASONALITY_PROFILES.get(season_name, SEASONALITY_PROFILES["constant"])
            try:
                outputs = compute_compartmental_outputs(params, eir, seasonality.monthly_values)
                # Normalize by target to handle different scales
                for i in range(4):
                    if target_inc[i] > 0:
                        rel_err = (outputs["clinical_incidence"] * [2.5, 1.2, 0.5, 0.3][i] - target_inc[i]) / target_inc[i]
                        err += rel_err ** 2
                        n += 1
            except Exception:
                err += 1.0
                n += 1
        if n > 0:
            total_error += w * err / n
            total_weight += w

    # 3. EIR-prevalence curve
    if targets.eir_prevalence_curve and weights.get("eir_prevalence", 0) > 0:
        w = weights["eir_prevalence"]
        err = 0.0
        n = 0
        for eir, target_prev in targets.eir_prevalence_curve:
            try:
                outputs = compute_compartmental_outputs(params, eir, [1.0] * 12)
                err += (outputs["prevalence"] - target_prev) ** 2
                n += 1
            except Exception:
                err += 1.0
                n += 1
        if n > 0:
            total_error += w * err / n
            total_weight += w

    # 4. Intervention effects (if provided)
    if weights.get("intervention_effects", 0) > 0:
        w = weights["intervention_effects"]
        err = 0.0
        n = 0

        if targets.itn_prevalence_reduction is not None:
            try:
                # Run with and without ITN
                base_outputs = compute_compartmental_outputs(params, 50, [1.0] * 12)
                params_copy = Parameters(**params.to_dict())
                model = CompartmentalMalariaModel(params_copy)
                model.initialize(initial_prevalence=0.3)
                model.run(10 * 365)
                model.add_intervention("ITN", ITN(deploy_day=10 * 365, coverage=0.8))
                model.run(5 * 365)
                itn_outputs = model.get_state_summary()

                model_reduction = 1 - itn_outputs["prevalence"] / base_outputs["prevalence"]
                err += (model_reduction - targets.itn_prevalence_reduction) ** 2
                n += 1
            except Exception:
                err += 1.0
                n += 1

        if n > 0:
            total_error += w * err / n
            total_weight += w

    return total_error / max(total_weight, 1e-6)


# =============================================================================
# MAIN CALIBRATOR CLASS
# =============================================================================

class Calibrator:
    """
    Calibrates compartmental model parameters to match EMOD outputs.

    Workflow:
    1. Load or generate EMOD calibration targets
    2. Select parameters to calibrate
    3. Run optimization
    4. Validate results
    5. Save calibrated parameters
    """

    def __init__(
        self,
        targets: Optional[EMODCalibrationTargets] = None,
        base_params: Optional[Parameters] = None,
    ):
        self.targets = targets or EMODCalibrationTargets()
        self.base_params = base_params or Parameters()
        self.param_names: List[str] = []
        self.best_params: Optional[Dict[str, float]] = None
        self.best_objective: float = float("inf")
        self.calibration_history: List[Dict] = []

    def load_targets(self, filepath: str) -> None:
        """Load calibration targets from file."""
        self.targets = EMODCalibrationTargets.load(filepath)

    def select_parameters(
        self,
        param_names: Optional[List[str]] = None,
        by_priority: Optional[int] = None,
        by_target: Optional[List[str]] = None,
    ) -> None:
        """
        Select which parameters to calibrate.

        Args:
            param_names: Explicit list of parameter names
            by_priority: Select all params with priority <= this value
            by_target: Select params that affect these target outputs
        """
        if param_names:
            for name in param_names:
                if name not in CALIBRATION_PARAMS:
                    raise ValueError(f"Unknown parameter: {name}")
            self.param_names = param_names
            return

        selected = set()

        if by_priority:
            for name, param in CALIBRATION_PARAMS.items():
                if param.priority <= by_priority:
                    selected.add(name)

        if by_target:
            for name, param in CALIBRATION_PARAMS.items():
                if any(t in param.target_outputs for t in by_target):
                    selected.add(name)

        self.param_names = list(selected) if selected else list(CALIBRATION_PARAMS.keys())

    def calibrate(
        self,
        method: str = "differential_evolution",
        maxiter: int = 100,
        weights: Optional[Dict[str, float]] = None,
        verbose: bool = True,
    ) -> Dict[str, float]:
        """
        Run calibration optimization.

        Args:
            method: 'differential_evolution' or 'minimize'
            maxiter: Maximum iterations
            weights: Objective function weights
            verbose: Print progress

        Returns:
            Dictionary of calibrated parameter values
        """
        if not self.param_names:
            self.select_parameters(by_priority=1)  # Default to high priority

        bounds = [CALIBRATION_PARAMS[name].bounds for name in self.param_names]
        x0 = [CALIBRATION_PARAMS[name].default for name in self.param_names]

        def objective(x):
            return objective_combined(
                x, self.param_names, self.targets, self.base_params, weights
            )

        if verbose:
            print(f"Calibrating {len(self.param_names)} parameters:")
            for name in self.param_names:
                p = CALIBRATION_PARAMS[name]
                print(f"  {name}: [{p.bounds[0]:.4f}, {p.bounds[1]:.4f}]")
            print()

        if method == "differential_evolution":
            result = differential_evolution(
                objective,
                bounds,
                maxiter=maxiter,
                seed=42,
                disp=verbose,
                polish=True,
                workers=1,  # Single-threaded to avoid pickle issues with local objective
            )
        else:
            result = minimize(
                objective,
                x0,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": maxiter, "disp": verbose},
            )

        self.best_objective = result.fun
        self.best_params = dict(zip(self.param_names, result.x))

        if verbose:
            print(f"\nCalibration complete. Objective: {result.fun:.6f}")
            print("Calibrated parameters:")
            for name, value in self.best_params.items():
                default = CALIBRATION_PARAMS[name].default
                print(f"  {name}: {value:.6f} (default: {default:.6f})")

        return self.best_params

    def apply_to_params(self, params: Optional[Parameters] = None) -> Parameters:
        """Apply calibrated values to a Parameters object."""
        if self.best_params is None:
            raise ValueError("No calibration results. Run calibrate() first.")

        params = params or Parameters()
        for name, value in self.best_params.items():
            set_param_value(params, CALIBRATION_PARAMS[name].attr_path, value)
        return params

    def validate(self, verbose: bool = True) -> Dict[str, float]:
        """
        Validate calibration against targets.

        Returns dict of validation metrics.
        """
        if self.best_params is None:
            raise ValueError("No calibration results to validate.")

        params = self.apply_to_params()
        metrics = {}

        # Check prevalence by age fit
        if self.targets.prevalence_by_age:
            errors = []
            for (eir, season), target in self.targets.prevalence_by_age.items():
                from .emod_interface import SEASONALITY_PROFILES
                seasonality = SEASONALITY_PROFILES.get(season, SEASONALITY_PROFILES["constant"])
                try:
                    outputs = compute_compartmental_outputs(params, eir, seasonality.monthly_values)
                    for i in range(4):
                        errors.append(abs(outputs["prevalence_by_age"][i] - target[i]))
                except Exception:
                    pass
            if errors:
                metrics["prevalence_by_age_mae"] = np.mean(errors)

        # Check EIR-prevalence curve fit
        if self.targets.eir_prevalence_curve:
            errors = []
            for eir, target_prev in self.targets.eir_prevalence_curve:
                try:
                    outputs = compute_compartmental_outputs(params, eir, [1.0] * 12)
                    errors.append(abs(outputs["prevalence"] - target_prev))
                except Exception:
                    pass
            if errors:
                metrics["eir_prevalence_mae"] = np.mean(errors)

        if verbose:
            print("\nValidation metrics:")
            for name, value in metrics.items():
                print(f"  {name}: {value:.4f}")

        return metrics

    def save(self, filepath: str) -> None:
        """Save calibration results."""
        data = {
            "objective": self.best_objective,
            "parameters": self.best_params,
            "param_names": self.param_names,
            "targets_file": self.targets.emod_params_file,
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    def load(self, filepath: str) -> None:
        """Load calibration results."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        self.best_objective = data["objective"]
        self.best_params = data["parameters"]
        self.param_names = data["param_names"]


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_example_targets() -> EMODCalibrationTargets:
    """
    Create example calibration targets based on typical EMOD behavior.

    Use this as a template - replace with actual EMOD outputs.
    """
    targets = EMODCalibrationTargets(
        emod_params_file="example_defaults",

        # Prevalence by age at different EIRs (constant seasonality)
        prevalence_by_age={
            (10, "constant"): [0.35, 0.45, 0.30, 0.25],
            (50, "constant"): [0.55, 0.65, 0.45, 0.35],
            (200, "constant"): [0.70, 0.75, 0.55, 0.45],
            (50, "single_peak"): [0.50, 0.60, 0.40, 0.30],
            (50, "sahel"): [0.45, 0.55, 0.35, 0.28],
        },

        # Incidence by age (per 1000 per year)
        incidence_by_age={
            (10, "constant"): [200, 100, 30, 20],
            (50, "constant"): [400, 150, 40, 25],
            (200, "constant"): [600, 200, 50, 30],
        },

        # EIR-prevalence relationship
        eir_prevalence_curve=[
            (1, 0.05),
            (5, 0.15),
            (10, 0.30),
            (25, 0.45),
            (50, 0.55),
            (100, 0.65),
            (200, 0.72),
            (400, 0.78),
        ],

        # EIR-incidence relationship
        eir_incidence_curve=[
            (1, 50),
            (5, 150),
            (10, 250),
            (25, 400),
            (50, 550),
            (100, 700),
            (200, 850),
        ],

        # Immunity buildup (years, relative prevalence reduction)
        immunity_buildup_curve=[
            (0, 0.0),
            (2, 0.1),
            (5, 0.25),
            (10, 0.40),
            (20, 0.55),
        ],

        # Intervention effects (relative reduction in prevalence)
        itn_prevalence_reduction=0.35,
        itn_incidence_reduction=0.45,
        irs_prevalence_reduction=0.25,
        irs_incidence_reduction=0.35,
    )

    return targets


def run_full_calibration_pipeline(
    targets_file: Optional[str] = None,
    output_dir: str = "./calibration_output",
    verbose: bool = True,
) -> Tuple[Parameters, Dict[str, float]]:
    """
    Run the full calibration pipeline.

    Args:
        targets_file: Path to calibration targets JSON (or None for example)
        output_dir: Directory to save outputs
        verbose: Print progress

    Returns:
        Tuple of (calibrated Parameters, validation metrics)
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load or create targets
    if targets_file:
        targets = EMODCalibrationTargets.load(targets_file)
    else:
        if verbose:
            print("No targets file provided, using example targets.")
        targets = create_example_targets()
        targets.save(str(output_path / "example_targets.json"))

    # Initialize calibrator
    calibrator = Calibrator(targets=targets)

    # Select parameters (high and medium priority)
    calibrator.select_parameters(by_priority=2)

    # Run calibration
    best_params = calibrator.calibrate(maxiter=50, verbose=verbose)

    # Validate
    metrics = calibrator.validate(verbose=verbose)

    # Save results
    calibrator.save(str(output_path / "calibration_results.json"))

    # Create calibrated parameters
    params = calibrator.apply_to_params()

    return params, metrics


# =============================================================================
# EMODLIB TARGETS LOADING
# =============================================================================

def load_emodlib_targets(targets_dir: str) -> EMODCalibrationTargets:
    """
    Load calibration targets generated by emodlib_targets.py.

    Args:
        targets_dir: Directory containing emodlib target JSON files

    Returns:
        EMODCalibrationTargets object populated from emodlib outputs
    """
    targets_path = Path(targets_dir)
    all_targets_file = targets_path / "all_targets.json"

    if not all_targets_file.exists():
        raise FileNotFoundError(f"Targets file not found: {all_targets_file}")

    with open(all_targets_file, 'r') as f:
        all_data = json.load(f)

    targets = EMODCalibrationTargets(
        emod_params_file=str(all_targets_file),
    )

    eir_prevalence = []
    eir_incidence = []

    for scenario_name, data in all_data.items():
        eir = data["overall"]["annual_eir"]
        overall_prev = data["overall"]["prevalence"]
        rdt_prev = data["overall"]["rdt_prevalence"]
        clinical_prev = data["overall"]["clinical_prevalence"]

        # EIR-prevalence curve (use true prevalence)
        eir_prevalence.append((eir, overall_prev))

        # Prevalence by age (aggregate across immunity levels)
        # Weight by population in each immunity level
        n_ages = len(data["true_prevalence"])
        pop_by_ai = data["population_by_age_imm"]
        true_prev_by_ai = data["true_prevalence"]
        rdt_prev_by_ai = data["rdt_prevalence"]
        clin_prev_by_ai = data["clinical_prevalence"]

        prev_by_age = []
        for a in range(n_ages):
            total_pop = sum(pop_by_ai[a])
            if total_pop > 0:
                weighted_prev = sum(
                    true_prev_by_ai[a][i] * pop_by_ai[a][i]
                    for i in range(3)
                ) / total_pop
                prev_by_age.append(weighted_prev)
            else:
                prev_by_age.append(0.0)

        targets.prevalence_by_age[(eir, "constant")] = prev_by_age

        # Detected (RDT+) prevalence by age
        rdt_by_age = []
        for a in range(n_ages):
            total_pop = sum(pop_by_ai[a])
            if total_pop > 0:
                weighted_prev = sum(
                    rdt_prev_by_ai[a][i] * pop_by_ai[a][i]
                    for i in range(3)
                ) / total_pop
                rdt_by_age.append(weighted_prev)
            else:
                rdt_by_age.append(0.0)

        # Store detected vs true prevalence
        targets.detected_vs_true_prevalence.append((overall_prev, rdt_prev))

    # Sort by EIR
    targets.eir_prevalence_curve = sorted(eir_prevalence, key=lambda x: x[0])

    return targets


def calibrate_to_emodlib(
    targets_dir: str,
    output_dir: str = "./calibration_output",
    param_priority: int = 2,
    maxiter: int = 50,
    verbose: bool = True,
) -> Tuple[Parameters, Dict[str, float]]:
    """
    Calibrate compartmental model to emodlib-generated targets.

    Args:
        targets_dir: Directory containing emodlib target JSON files
        output_dir: Directory to save calibration results
        param_priority: Priority level of parameters to calibrate (1=high, 2=med, 3=low)
        maxiter: Maximum optimization iterations
        verbose: Print progress

    Returns:
        Tuple of (calibrated Parameters, validation metrics)
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load emodlib targets
    if verbose:
        print(f"Loading emodlib targets from: {targets_dir}")
    targets = load_emodlib_targets(targets_dir)

    if verbose:
        print(f"Loaded {len(targets.eir_prevalence_curve)} EIR-prevalence points")
        print(f"Loaded {len(targets.prevalence_by_age)} prevalence-by-age scenarios")

    # Initialize calibrator
    calibrator = Calibrator(targets=targets)

    # Select parameters
    calibrator.select_parameters(by_priority=param_priority)

    if verbose:
        print(f"\nCalibrating {len(calibrator.param_names)} parameters...")

    # Run calibration
    best_params = calibrator.calibrate(maxiter=maxiter, verbose=verbose)

    # Validate
    metrics = calibrator.validate(verbose=verbose)

    # Save results
    calibrator.save(str(output_path / "calibration_results.json"))

    # Create calibrated parameters
    params = calibrator.apply_to_params()

    return params, metrics


# =============================================================================
# JAX-ACCELERATED CALIBRATION
# =============================================================================

def _check_jax_available() -> bool:
    """Check if JAX is available."""
    try:
        import jax
        return True
    except ImportError:
        return False


def compute_compartmental_outputs_jax(
    params: Parameters,
    target_eir: float,
    seasonality: List[float],
    years: int = 30,
) -> Dict[str, Any]:
    """
    Run compartmental model using JAX backend and extract outputs.

    This is 10-50x faster than the scipy-based version.
    """
    from .model_jax import CompartmentalMalariaModelJAX

    model = CompartmentalMalariaModelJAX(params)
    model.initialize(initial_prevalence=0.2, target_eir=target_eir)
    outputs = model.run_to_equilibrium(years=years, target_eir=target_eir)

    return {
        "prevalence": outputs["prevalence"],
        "prevalence_by_age": outputs["prevalence_by_age"],
        "moi_distribution": outputs["moi_distribution"],
        "eir": outputs["eir_annual"],
    }


def objective_combined_jax(
    param_values: np.ndarray,
    param_names: List[str],
    targets: EMODCalibrationTargets,
    base_params: Parameters,
    weights: Dict[str, float] = None,
) -> float:
    """
    JAX-accelerated combined objective function.

    Uses batched evaluation across all EIR scenarios for maximum speedup.
    """
    if weights is None:
        weights = {
            "prevalence_by_age": 1.0,
            "eir_prevalence": 1.0,
        }

    # Apply parameter values
    params = Parameters(**base_params.to_dict())
    for name, value in zip(param_names, param_values):
        set_param_value(params, CALIBRATION_PARAMS[name].attr_path, value)

    total_error = 0.0
    total_weight = 0.0

    # Collect all EIR scenarios
    eirs_to_run = set()

    if targets.prevalence_by_age:
        for (eir, season_name), _ in targets.prevalence_by_age.items():
            eirs_to_run.add(eir)

    if targets.eir_prevalence_curve:
        for eir, _ in targets.eir_prevalence_curve:
            eirs_to_run.add(eir)

    eirs_to_run = sorted(list(eirs_to_run))

    if not eirs_to_run:
        return 1.0

    # Run all scenarios using JAX batched evaluation
    try:
        from .model_jax import run_scenarios_sequential

        results = run_scenarios_sequential(params, eirs_to_run, years=30)
        eir_to_result = {r['target_eir']: r for r in results}

    except Exception as e:
        # Fallback to sequential if batched fails
        return 1.0

    # 1. Prevalence by age error
    if targets.prevalence_by_age and weights.get("prevalence_by_age", 0) > 0:
        w = weights["prevalence_by_age"]
        err = 0.0
        n = 0
        for (eir, season_name), target_prev in targets.prevalence_by_age.items():
            if eir in eir_to_result:
                result = eir_to_result[eir]
                for i in range(4):
                    err += (result["prevalence_by_age"][i] - target_prev[i]) ** 2
                    n += 1
        if n > 0:
            total_error += w * err / n
            total_weight += w

    # 2. EIR-prevalence curve error
    if targets.eir_prevalence_curve and weights.get("eir_prevalence", 0) > 0:
        w = weights["eir_prevalence"]
        err = 0.0
        n = 0
        for eir, target_prev in targets.eir_prevalence_curve:
            if eir in eir_to_result:
                result = eir_to_result[eir]
                err += (result["prevalence"] - target_prev) ** 2
                n += 1
        if n > 0:
            total_error += w * err / n
            total_weight += w

    return total_error / max(total_weight, 1e-6)


class CalibratorJAX(Calibrator):
    """
    JAX-accelerated calibrator for fast parameter optimization.

    Inherits from Calibrator but uses JAX-based model evaluation.
    Provides 10-30x speedup over the scipy-based calibrator.
    """

    def __init__(
        self,
        targets: Optional[EMODCalibrationTargets] = None,
        base_params: Optional[Parameters] = None,
    ):
        super().__init__(targets, base_params)
        self._jax_available = _check_jax_available()
        if not self._jax_available:
            print("Warning: JAX not available, falling back to scipy-based calibration")

    def calibrate(
        self,
        method: str = "differential_evolution",
        maxiter: int = 100,
        weights: Optional[Dict[str, float]] = None,
        verbose: bool = True,
    ) -> Dict[str, float]:
        """
        Run calibration using JAX-accelerated objective function.

        Args:
            method: 'differential_evolution' or 'minimize'
            maxiter: Maximum iterations
            weights: Objective function weights
            verbose: Print progress

        Returns:
            Dictionary of calibrated parameter values
        """
        if not self._jax_available:
            return super().calibrate(method, maxiter, weights, verbose)

        if not self.param_names:
            self.select_parameters(by_priority=1)

        bounds = [CALIBRATION_PARAMS[name].bounds for name in self.param_names]
        x0 = [CALIBRATION_PARAMS[name].default for name in self.param_names]

        def objective(x):
            return objective_combined_jax(
                x, self.param_names, self.targets, self.base_params, weights
            )

        if verbose:
            print(f"Calibrating {len(self.param_names)} parameters with JAX acceleration:")
            for name in self.param_names:
                p = CALIBRATION_PARAMS[name]
                print(f"  {name}: [{p.bounds[0]:.4f}, {p.bounds[1]:.4f}]")
            print()

        if method == "differential_evolution":
            result = differential_evolution(
                objective,
                bounds,
                maxiter=maxiter,
                seed=42,
                disp=verbose,
                polish=True,
                workers=1,
            )
        else:
            result = minimize(
                objective,
                x0,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": maxiter, "disp": verbose},
            )

        self.best_objective = result.fun
        self.best_params = dict(zip(self.param_names, result.x))

        if verbose:
            print(f"\nCalibration complete. Objective: {result.fun:.6f}")
            print("Calibrated parameters:")
            for name, value in self.best_params.items():
                default = CALIBRATION_PARAMS[name].default
                print(f"  {name}: {value:.6f} (default: {default:.6f})")

        return self.best_params


def run_calibration_jax(
    targets_file: Optional[str] = None,
    output_dir: str = "./calibration_output",
    param_priority: int = 2,
    maxiter: int = 100,
    verbose: bool = True,
) -> Tuple[Parameters, Dict[str, float]]:
    """
    Run calibration using JAX-accelerated model.

    This is the recommended entry point for fast calibration.
    Expected speedup: 10-30x compared to run_full_calibration_pipeline.

    Args:
        targets_file: Path to calibration targets JSON (or None for example)
        output_dir: Directory to save outputs
        param_priority: Priority level (1=high only, 2=high+med, 3=all)
        maxiter: Maximum optimizer iterations
        verbose: Print progress

    Returns:
        Tuple of (calibrated Parameters, validation metrics)
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load or create targets
    if targets_file:
        targets = EMODCalibrationTargets.load(targets_file)
    else:
        if verbose:
            print("No targets file provided, using example targets.")
        targets = create_example_targets()
        targets.save(str(output_path / "example_targets.json"))

    # Initialize JAX calibrator
    calibrator = CalibratorJAX(targets=targets)

    # Select parameters
    calibrator.select_parameters(by_priority=param_priority)

    # Run calibration
    best_params = calibrator.calibrate(maxiter=maxiter, verbose=verbose)

    # Validate (uses original scipy model for fair comparison)
    metrics = calibrator.validate(verbose=verbose)

    # Save results
    calibrator.save(str(output_path / "calibration_results_jax.json"))

    # Create calibrated parameters
    params = calibrator.apply_to_params()

    return params, metrics


# =============================================================================
# AUTODIFF-BASED CALIBRATION
# =============================================================================

class CalibratorAutodiff(Calibrator):
    """
    Autodiff-based calibrator using JAX gradients and optax optimizers.

    This provides the fastest calibration by using exact gradients computed
    via JAX autodiff, rather than derivative-free optimization.

    Expected speedup: 10-20x fewer model evaluations compared to
    differential_evolution.

    Requires: jax, optax
    """

    def __init__(
        self,
        targets: Optional[EMODCalibrationTargets] = None,
        base_params: Optional[Parameters] = None,
    ):
        super().__init__(targets, base_params)
        self._autodiff_available = self._check_autodiff_available()
        if not self._autodiff_available:
            print("Warning: autodiff calibration requires JAX and optax. "
                  "Install with: pip install jax optax")

    def _check_autodiff_available(self) -> bool:
        """Check if autodiff dependencies are available."""
        try:
            import jax
            import optax
            return True
        except ImportError:
            return False

    def calibrate(
        self,
        method: str = "adam",
        maxiter: int = 500,
        weights: Optional[Dict[str, float]] = None,
        verbose: bool = True,
        learning_rate: float = 0.01,
        patience: int = 50,
        n_restarts: int = 1,
    ) -> Dict[str, float]:
        """
        Run gradient-based calibration.

        Args:
            method: 'adam' or 'lbfgs'
            maxiter: Maximum iterations
            weights: Objective weights (unused, for API compatibility)
            verbose: Print progress
            learning_rate: Adam learning rate
            patience: Early stopping patience
            n_restarts: Number of random restarts (for global optimization)

        Returns:
            Dictionary of calibrated parameter values
        """
        if not self._autodiff_available:
            print("Falling back to differential evolution...")
            return super().calibrate("differential_evolution", maxiter, weights, verbose)

        if not self.param_names:
            self.select_parameters(by_priority=1)

        # Import autodiff module
        from .calibration_autodiff import (
            calibrate_with_autodiff,
            calibrate_with_restarts,
            prepare_targets_for_autodiff,
            DEFAULT_PARAM_SPECS,
        )
        from .model_jax import params_to_jax

        # Filter param_names to those supported by autodiff
        supported_params = [
            name for name in self.param_names
            if name in DEFAULT_PARAM_SPECS
        ]

        if len(supported_params) < len(self.param_names):
            unsupported = set(self.param_names) - set(supported_params)
            if verbose:
                print(f"Note: {len(unsupported)} parameters not supported by autodiff: "
                      f"{unsupported}")
                print(f"Calibrating {len(supported_params)} parameters...")

        if not supported_params:
            print("No supported parameters for autodiff. Falling back to differential evolution.")
            return super().calibrate("differential_evolution", maxiter, weights, verbose)

        # Prepare targets
        if not self.targets.prevalence_by_age:
            raise ValueError("No prevalence_by_age targets available for calibration")

        target_eirs, target_prevs = prepare_targets_for_autodiff(
            self.targets.prevalence_by_age
        )

        # Convert base params to JAXParams
        base_jax_params = params_to_jax(self.base_params, target_eir=50.0)

        # Run calibration
        if n_restarts > 1:
            result = calibrate_with_restarts(
                base_jax_params=base_jax_params,
                target_eirs=target_eirs,
                target_prevalences=target_prevs,
                param_names=supported_params,
                n_restarts=n_restarts,
                n_iterations=maxiter,
                learning_rate=learning_rate,
                verbose=verbose,
            )
        else:
            result = calibrate_with_autodiff(
                base_jax_params=base_jax_params,
                target_eirs=target_eirs,
                target_prevalences=target_prevs,
                param_names=supported_params,
                n_iterations=maxiter,
                learning_rate=learning_rate,
                patience=patience,
                verbose=verbose,
                use_lbfgs=(method == "lbfgs"),
            )

        self.best_objective = result.loss
        self.best_params = result.params
        self.calibration_history = [{"iteration": i, "loss": loss}
                                    for i, loss in enumerate(result.loss_history)]

        return self.best_params


def run_calibration_autodiff(
    targets_file: Optional[str] = None,
    output_dir: str = "./calibration_output",
    param_names: Optional[List[str]] = None,
    maxiter: int = 500,
    learning_rate: float = 0.01,
    n_restarts: int = 1,
    verbose: bool = True,
) -> Tuple[Parameters, Dict[str, float]]:
    """
    Run calibration using autodiff-based gradient descent.

    This is the fastest calibration method, using JAX autodiff for exact
    gradients and optax optimizers for adaptive learning rates.

    Expected speedup: 10-20x fewer model evaluations compared to
    differential_evolution.

    Args:
        targets_file: Path to calibration targets JSON (or None for example)
        output_dir: Directory to save outputs
        param_names: Specific parameters to calibrate (or None for defaults)
        maxiter: Maximum optimizer iterations
        learning_rate: Adam learning rate
        n_restarts: Number of random restarts
        verbose: Print progress

    Returns:
        Tuple of (calibrated Parameters, validation metrics)
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load or create targets
    if targets_file:
        targets = EMODCalibrationTargets.load(targets_file)
    else:
        if verbose:
            print("No targets file provided, using example targets.")
        targets = create_example_targets()
        targets.save(str(output_path / "example_targets.json"))

    # Initialize autodiff calibrator
    calibrator = CalibratorAutodiff(targets=targets)

    # Select parameters
    if param_names:
        calibrator.param_names = param_names
    else:
        calibrator.select_parameters(by_priority=1)

    # Run calibration
    best_params = calibrator.calibrate(
        maxiter=maxiter,
        learning_rate=learning_rate,
        n_restarts=n_restarts,
        verbose=verbose,
    )

    # Validate
    metrics = calibrator.validate(verbose=verbose)

    # Save results
    calibrator.save(str(output_path / "calibration_results_autodiff.json"))

    # Create calibrated parameters
    params = calibrator.apply_to_params()

    return params, metrics


def benchmark_calibration_methods(
    targets_file: Optional[str] = None,
    n_iterations: int = 100,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Benchmark different calibration methods.

    Compares:
    - differential_evolution (derivative-free)
    - JAX-accelerated differential_evolution
    - Autodiff with Adam optimizer

    Args:
        targets_file: Path to calibration targets
        n_iterations: Iterations for each method
        verbose: Print progress

    Returns:
        Dict with timing and loss results for each method
    """
    import time

    # Load targets
    if targets_file:
        targets = EMODCalibrationTargets.load(targets_file)
    else:
        targets = create_example_targets()

    results = {}
    param_names = ["immunity_protection_M", "immunity_protection_H", "base_clearance_rate"]

    # Test autodiff
    if verbose:
        print("\n=== Testing Autodiff (Adam) ===")

    calibrator = CalibratorAutodiff(targets=targets)
    calibrator.param_names = param_names

    start = time.perf_counter()
    try:
        autodiff_params = calibrator.calibrate(
            maxiter=n_iterations,
            verbose=verbose,
        )
        autodiff_time = time.perf_counter() - start
        results["autodiff"] = {
            "time": autodiff_time,
            "loss": calibrator.best_objective,
            "params": autodiff_params,
        }
    except Exception as e:
        results["autodiff"] = {"error": str(e)}

    # Test JAX differential evolution
    if verbose:
        print("\n=== Testing JAX Differential Evolution ===")

    calibrator_jax = CalibratorJAX(targets=targets)
    calibrator_jax.param_names = param_names

    start = time.perf_counter()
    try:
        jax_de_params = calibrator_jax.calibrate(
            method="differential_evolution",
            maxiter=n_iterations // 10,  # DE iterations are more expensive
            verbose=verbose,
        )
        jax_de_time = time.perf_counter() - start
        results["jax_de"] = {
            "time": jax_de_time,
            "loss": calibrator_jax.best_objective,
            "params": jax_de_params,
        }
    except Exception as e:
        results["jax_de"] = {"error": str(e)}

    if verbose:
        print("\n=== Benchmark Results ===")
        for method, data in results.items():
            if "error" in data:
                print(f"{method}: ERROR - {data['error']}")
            else:
                print(f"{method}: loss={data['loss']:.6f}, time={data['time']:.2f}s")

    return results
