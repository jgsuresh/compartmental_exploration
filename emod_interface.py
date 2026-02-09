"""
Interface for EMOD parameters and calibration target generation.

This module:
1. Defines EMODMalariaParameters to capture key EMOD config values
2. Maps EMOD parameters to compartmental model behavior
3. Generates calibration targets (synthetic or from EMOD runs)
"""

import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Any


# =============================================================================
# EMOD PARAMETER DEFINITIONS
# =============================================================================

@dataclass
class EMODMalariaParameters:
    """
    Key EMOD malaria parameters that affect epidemiological outputs.

    These are extracted from EMOD config.json. When these change,
    the compartmental model should be recalibrated.

    Structure matches EMOD config format for easy loading.
    """

    # --- Antibody/Immunity Parameters ---
    Antibody_CSP_Decay_Days: float = 90.0
    Antibody_CSP_Killing_Threshold: float = 20.0
    Antibody_CSP_Killing_Inverse_Width: float = 1.5
    Antibody_Capacity_Growth_Rate: float = 0.09
    Antibody_IRBC_Kill_Rate: float = 1.596
    Antibody_Memory_Level: float = 0.34
    Antibody_Stimulation_C50: float = 30.0
    Antigen_Switch_Rate: float = 7.65e-10
    Max_MSP1_Antibody_Growthrate: float = 0.045
    Nonspecific_Antibody_Growth_Rate_Factor: float = 0.5
    Nonspecific_Antigenicity_Factor: float = 0.415

    # --- Infection Parameters ---
    Incubation_Period_Constant: float = 7.0
    Max_Individual_Infections: int = 3
    Falciparum_MSP_Variants: int = 32
    Falciparum_Nonspecific_Types: int = 76
    Falciparum_PfEMP1_Variants: int = 1070

    # --- Gametocyte Parameters ---
    Base_Gametocyte_Production_Rate: float = 0.06150582
    Base_Gametocyte_Fraction_Male: float = 0.2
    Base_Gametocyte_Mosquito_Survival_Rate: float = 0.002011099
    Gametocyte_Stage_Survival_Rate: float = 0.588569307
    Cytokine_Gametocyte_Inactivation: float = 0.01667
    Number_Of_Asexual_Cycles_Without_Gametocytes: int = 1

    # --- Clinical Parameters ---
    Clinical_Fever_Threshold_High: float = 1.5
    Clinical_Fever_Threshold_Low: float = 0.5
    Min_Days_Between_Clinical_Incidents: float = 14.0
    Pyrogenic_Threshold: float = 15000.0
    Fever_IRBC_Kill_Rate: float = 1.4

    # --- Severity/Mortality Thresholds ---
    Anemia_Mortality_Threshold: float = 0.655
    Anemia_Severe_Threshold: float = 4.51
    Fever_Mortality_Threshold: float = 3.4
    Fever_Severe_Threshold: float = 3.98
    Parasite_Mortality_Threshold: float = 851138.0
    Parasite_Severe_Threshold: float = 851031.0

    # --- Parasite Parameters ---
    MSP1_Merozoite_Kill_Fraction: float = 0.512
    Merozoites_Per_Hepatocyte: int = 15000
    Merozoites_Per_Schizont: int = 16
    RBC_Destruction_Multiplier: float = 3.29
    Erythropoiesis_Anemia_Effect: float = 3.5
    Min_Adapted_Response: float = 0.05

    # --- Transmission Parameters ---
    Mean_Sporozoites_Per_Bite: int = 11
    Base_Sporozoite_Survival_Fraction: float = 0.25

    # --- Maternal Antibodies ---
    Maternal_Antibody_Decay_Rate: float = 0.01
    Maternal_Antibody_Protection: float = 0.1327

    # --- Vector Parameters (simplified - single species average) ---
    Adult_Life_Expectancy: float = 20.0
    Days_Between_Feeds: float = 3.0
    Anthropophily: float = 0.75  # Average of gambiae/funestus
    Indoor_Feeding_Fraction: float = 0.5
    Transmission_Rate: float = 0.9
    Acquire_Modifier: float = 0.8
    Egg_Batch_Size: float = 100.0
    Aquatic_Mortality_Rate: float = 0.1
    Immature_Duration: float = 2.0

    # --- Larval Habitat (monthly values, normalized) ---
    # Default: relatively constant with slight seasonal variation
    Monthly_Habitat_Values: List[float] = field(default_factory=lambda: [
        0.87, 0.82, 0.85, 0.90, 0.95, 0.93, 0.89, 0.87, 0.87, 0.94, 1.0, 0.97
    ])

    @classmethod
    def from_emod_config(cls, config_path: str) -> "EMODMalariaParameters":
        """
        Load parameters from an EMOD config JSON file.

        Handles both flat config and nested {"parameters": {...}} format.
        """
        with open(config_path, 'r') as f:
            data = json.load(f)

        # Handle nested format
        if "parameters" in data:
            params = data["parameters"]
        else:
            params = data

        # Extract values, using defaults for missing keys
        kwargs = {}

        # Direct mappings
        direct_keys = [
            "Antibody_CSP_Decay_Days", "Antibody_CSP_Killing_Threshold",
            "Antibody_CSP_Killing_Inverse_Width", "Antibody_Capacity_Growth_Rate",
            "Antibody_IRBC_Kill_Rate", "Antibody_Memory_Level",
            "Antibody_Stimulation_C50", "Antigen_Switch_Rate",
            "Max_MSP1_Antibody_Growthrate", "Nonspecific_Antibody_Growth_Rate_Factor",
            "Nonspecific_Antigenicity_Factor", "Incubation_Period_Constant",
            "Max_Individual_Infections", "Falciparum_MSP_Variants",
            "Falciparum_Nonspecific_Types", "Falciparum_PfEMP1_Variants",
            "Base_Gametocyte_Production_Rate", "Base_Gametocyte_Fraction_Male",
            "Base_Gametocyte_Mosquito_Survival_Rate", "Gametocyte_Stage_Survival_Rate",
            "Cytokine_Gametocyte_Inactivation", "Number_Of_Asexual_Cycles_Without_Gametocytes",
            "Clinical_Fever_Threshold_High", "Clinical_Fever_Threshold_Low",
            "Min_Days_Between_Clinical_Incidents", "Pyrogenic_Threshold",
            "Fever_IRBC_Kill_Rate", "Anemia_Mortality_Threshold",
            "Anemia_Severe_Threshold", "Fever_Mortality_Threshold",
            "Fever_Severe_Threshold", "Parasite_Mortality_Threshold",
            "Parasite_Severe_Threshold", "MSP1_Merozoite_Kill_Fraction",
            "Merozoites_Per_Hepatocyte", "Merozoites_Per_Schizont",
            "RBC_Destruction_Multiplier", "Erythropoiesis_Anemia_Effect",
            "Min_Adapted_Response", "Mean_Sporozoites_Per_Bite",
            "Base_Sporozoite_Survival_Fraction", "Maternal_Antibody_Decay_Rate",
            "Maternal_Antibody_Protection",
        ]

        for key in direct_keys:
            if key in params:
                kwargs[key] = params[key]

        # Extract vector parameters (average across species if multiple)
        if "Vector_Species_Params" in params and params["Vector_Species_Params"]:
            vsp = params["Vector_Species_Params"]
            n_species = len(vsp)

            kwargs["Adult_Life_Expectancy"] = sum(v.get("Adult_Life_Expectancy", 20) for v in vsp) / n_species
            kwargs["Days_Between_Feeds"] = sum(v.get("Days_Between_Feeds", 3) for v in vsp) / n_species
            kwargs["Anthropophily"] = sum(v.get("Anthropophily", 0.75) for v in vsp) / n_species
            kwargs["Indoor_Feeding_Fraction"] = sum(v.get("Indoor_Feeding_Fraction", 0.5) for v in vsp) / n_species
            kwargs["Transmission_Rate"] = sum(v.get("Transmission_Rate", 0.9) for v in vsp) / n_species
            kwargs["Acquire_Modifier"] = sum(v.get("Acquire_Modifier", 0.8) for v in vsp) / n_species
            kwargs["Egg_Batch_Size"] = sum(v.get("Egg_Batch_Size", 100) for v in vsp) / n_species
            kwargs["Aquatic_Mortality_Rate"] = sum(v.get("Aquatic_Mortality_Rate", 0.1) for v in vsp) / n_species
            kwargs["Immature_Duration"] = sum(v.get("Immature_Duration", 2) for v in vsp) / n_species

            # Extract habitat seasonality (use first species with valid data)
            for v in vsp:
                if "Habitats" in v and v["Habitats"]:
                    hab = v["Habitats"][0]
                    if "Capacity_Distribution_Over_Time" in hab:
                        kwargs["Monthly_Habitat_Values"] = hab["Capacity_Distribution_Over_Time"]["Values"]
                        break

        return cls(**kwargs)

    def save(self, filepath: str) -> None:
        """Save parameters to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, filepath: str) -> "EMODMalariaParameters":
        """Load parameters from JSON file (our format or EMOD config)."""
        with open(filepath, 'r') as f:
            data = json.load(f)

        # Check if it's an EMOD config format
        if "parameters" in data:
            return cls.from_emod_config(filepath)

        # Check if it has EMOD-style keys at top level
        if "Vector_Species_Params" in data:
            return cls.from_emod_config(filepath)

        # Otherwise assume our simplified format
        return cls(**data)


# =============================================================================
# CALIBRATION WORKFLOW
# =============================================================================
#
# The compartmental model is calibrated to match EMOD's EMERGENT BEHAVIOR,
# not through direct parameter mapping. The workflow is:
#
# 1. EMOD parameters -> Run EMOD simulations -> Emergent outputs (targets)
#    - Prevalence by age at various EIR levels
#    - EIR-prevalence relationship (saturation curve)
#    - EIR-incidence relationship
#    - Immunity buildup rate (age-prevalence patterns)
#    - Intervention effect sizes (ITN, IRS impact)
#
# 2. Targets -> Optimize compartmental parameters -> Fitted model
#    - Adjust immunity_protection, base_clearance_rate, etc.
#    - Minimize difference between compartmental and EMOD outputs
#    - No direct parameter-to-parameter mapping
#
# 3. When EMOD parameters change -> Regenerate targets -> Recalibrate
#
# This ensures the compartmental model captures EMOD's complex emergent
# dynamics (immunity acquisition, superinfection effects, etc.) without
# trying to replicate its mechanistic details.


# =============================================================================
# SEASONALITY PROFILES
# =============================================================================

@dataclass
class SeasonalityProfile:
    """Monthly larval habitat multipliers (12 values)."""
    name: str
    monthly_values: List[float] = field(default_factory=lambda: [1.0] * 12)


SEASONALITY_PROFILES = {
    "constant": SeasonalityProfile(
        name="constant",
        monthly_values=[1.0] * 12
    ),
    "single_peak": SeasonalityProfile(
        name="single_peak",
        monthly_values=[0.2, 0.2, 0.3, 0.5, 0.8, 1.0, 1.0, 0.9, 0.6, 0.4, 0.3, 0.2]
    ),
    "double_peak": SeasonalityProfile(
        name="double_peak",
        monthly_values=[0.3, 0.2, 0.4, 0.8, 1.0, 0.6, 0.3, 0.4, 0.8, 1.0, 0.6, 0.3]
    ),
    "sahel": SeasonalityProfile(
        name="sahel",
        monthly_values=[0.05, 0.02, 0.02, 0.05, 0.1, 0.3, 0.7, 1.0, 0.8, 0.3, 0.1, 0.05]
    ),
    "perennial": SeasonalityProfile(
        name="perennial",
        monthly_values=[0.8, 0.7, 0.8, 0.9, 1.0, 1.0, 0.9, 0.9, 1.0, 1.0, 0.9, 0.8]
    ),
    "southern_africa": SeasonalityProfile(
        name="southern_africa",
        monthly_values=[1.0, 0.9, 0.7, 0.4, 0.2, 0.1, 0.1, 0.1, 0.2, 0.4, 0.7, 0.9]
    ),
}


# =============================================================================
# CALIBRATION TARGET GENERATION
# =============================================================================

def generate_synthetic_targets(
    emod_params: EMODMalariaParameters,
    eir_levels: List[float] = [5, 10, 25, 50, 100, 200],
    seasonality_profiles: List[str] = ["constant", "single_peak", "sahel"],
) -> Dict[str, Any]:
    """
    Generate synthetic calibration targets based on EMOD parameters.

    Uses empirical relationships from EMOD validation studies to approximate
    what EMOD would produce without actually running simulations.

    Returns a dictionary suitable for EMODCalibrationTargets.
    """
    # Map EMOD params to factors that affect outputs
    immunity_factor = emod_params.Antibody_IRBC_Kill_Rate / 1.596
    clinical_factor = 1.0 / ((emod_params.Clinical_Fever_Threshold_Low + emod_params.Clinical_Fever_Threshold_High) / 2.0)
    gametocyte_factor = emod_params.Base_Gametocyte_Production_Rate / 0.06
    variant_factor = (emod_params.Falciparum_PfEMP1_Variants / 1070) ** 0.3

    targets = {
        "prevalence_by_age": {},
        "incidence_by_age": {},
        "eir_prevalence_curve": [],
        "eir_incidence_curve": [],
        "immunity_buildup_curve": [],
        "itn_prevalence_reduction": None,
        "itn_incidence_reduction": None,
        "irs_prevalence_reduction": None,
        "irs_incidence_reduction": None,
    }

    # EIR-prevalence relationship (saturating curve)
    # Shape: prev = prev_max * (1 - exp(-k * EIR^a))
    k = 0.04 / immunity_factor  # Higher immunity -> lower prevalence
    a = 0.55  # Sub-linear relationship
    prev_max = min(0.85, 0.75 * variant_factor)  # Max prevalence depends on variants

    for eir in eir_levels:
        prev = prev_max * (1 - np.exp(-k * (eir ** a)))
        targets["eir_prevalence_curve"].append((float(eir), float(prev)))

        # Incidence follows similar pattern but with clinical factor
        # Peaks at moderate EIR then slightly declines (immunity effect)
        inc_base = 800 * clinical_factor * (1 - np.exp(-0.02 * eir)) * np.exp(-0.001 * eir * immunity_factor)
        targets["eir_incidence_curve"].append((float(eir), float(inc_base)))

    # Prevalence by age at different EIRs
    # Age pattern: peaks in 5-15, lower in adults (immunity), lower in <5 (maternal antibodies early)
    for eir in [10, 50, 200]:
        eir_prev = dict(targets["eir_prevalence_curve"]).get(eir, 0.5)
        eir_inc = dict(targets["eir_incidence_curve"]).get(eir, 500)

        # Age-specific prevalence factors
        # Higher EIR -> flatter age curve (more uniform immunity)
        eir_norm = min(1.0, eir / 100)

        # <5y: maternal antibodies protect early, but less exposure
        u5_factor = 0.85 + 0.1 * eir_norm

        # 5-15y: peak exposure, building immunity
        school_factor = 1.15 - 0.1 * eir_norm

        # 15-50y: established immunity
        adult_factor = 0.85 + 0.15 * eir_norm * immunity_factor

        # 50+: waning immunity
        elderly_factor = 0.7 + 0.1 * eir_norm

        age_prev = [
            eir_prev * u5_factor,
            eir_prev * school_factor,
            eir_prev * adult_factor,
            eir_prev * elderly_factor,
        ]

        # Clinical incidence by age (much higher in young)
        age_inc = [
            eir_inc * 2.5 / immunity_factor,  # <5y: highest
            eir_inc * 1.2 / immunity_factor,  # 5-15y
            eir_inc * 0.5,                     # 15-50y
            eir_inc * 0.3,                     # 50+y
        ]

        for season_name in seasonality_profiles:
            season = SEASONALITY_PROFILES.get(season_name, SEASONALITY_PROFILES["constant"])
            avg_season = np.mean(season.monthly_values)

            # Seasonal adjustment
            seasonal_factor = 0.85 + 0.15 * avg_season

            key = f"{eir}|{season_name}"
            targets["prevalence_by_age"][key] = [p * seasonal_factor for p in age_prev]
            targets["incidence_by_age"][key] = [i * seasonal_factor for i in age_inc]

    # Immunity buildup curve (relative prevalence reduction over years)
    # Based on age-specific antibody development
    memory_factor = emod_params.Antibody_Memory_Level / 0.34
    growth_factor = emod_params.Antibody_Capacity_Growth_Rate / 0.09

    targets["immunity_buildup_curve"] = [
        (0.0, 0.0),
        (2.0, 0.1 * growth_factor),
        (5.0, 0.25 * growth_factor),
        (10.0, 0.4 * growth_factor * memory_factor),
        (20.0, 0.55 * growth_factor * memory_factor),
    ]

    # Intervention effects
    # ITN effect depends on indoor feeding fraction
    indoor_factor = emod_params.Indoor_Feeding_Fraction / 0.5
    targets["itn_prevalence_reduction"] = 0.35 * indoor_factor
    targets["itn_incidence_reduction"] = 0.45 * indoor_factor
    targets["irs_prevalence_reduction"] = 0.25 * indoor_factor
    targets["irs_incidence_reduction"] = 0.35 * indoor_factor

    return targets


def save_calibration_targets(targets: Dict[str, Any], filepath: str) -> None:
    """Save calibration targets to JSON file."""
    # Convert tuple keys to strings for JSON serialization
    json_targets = {
        "eir_prevalence_curve": targets["eir_prevalence_curve"],
        "eir_incidence_curve": targets["eir_incidence_curve"],
        "immunity_buildup_curve": targets["immunity_buildup_curve"],
        "itn_prevalence_reduction": targets["itn_prevalence_reduction"],
        "itn_incidence_reduction": targets["itn_incidence_reduction"],
        "irs_prevalence_reduction": targets["irs_prevalence_reduction"],
        "irs_incidence_reduction": targets["irs_incidence_reduction"],
        "prevalence_by_age": targets["prevalence_by_age"],
        "incidence_by_age": targets["incidence_by_age"],
    }
    with open(filepath, 'w') as f:
        json.dump(json_targets, f, indent=2)


def load_calibration_targets(filepath: str) -> Dict[str, Any]:
    """Load calibration targets from JSON file."""
    with open(filepath, 'r') as f:
        data = json.load(f)

    # Convert string keys back to tuples where needed
    targets = {
        "eir_prevalence_curve": [tuple(x) for x in data.get("eir_prevalence_curve", [])],
        "eir_incidence_curve": [tuple(x) for x in data.get("eir_incidence_curve", [])],
        "immunity_buildup_curve": [tuple(x) for x in data.get("immunity_buildup_curve", [])],
        "itn_prevalence_reduction": data.get("itn_prevalence_reduction"),
        "itn_incidence_reduction": data.get("itn_incidence_reduction"),
        "irs_prevalence_reduction": data.get("irs_prevalence_reduction"),
        "irs_incidence_reduction": data.get("irs_incidence_reduction"),
        "prevalence_by_age": data.get("prevalence_by_age", {}),
        "incidence_by_age": data.get("incidence_by_age", {}),
    }
    return targets
