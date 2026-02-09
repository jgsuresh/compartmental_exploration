"""
Calibration Pipeline for Compartmental Malaria Model

Fits the compartmental model to match EMOD's EMERGENT BEHAVIOR.

IMPORTANT: There is NO direct parameter mapping between EMOD and the
compartmental model. Instead:

  EMOD params -> Run EMOD -> Emergent outputs (targets)
                                    |
                                    v
  Compartmental params <- Optimize to match <- Targets

The optimizer adjusts compartmental parameters until the model produces
the same emergent behavior as EMOD across multiple scenarios.

USAGE:
------
1. Generate targets from EMOD (run simulations or use synthetic approximation):
   python -m compartmental_exploration.calibration_pipeline generate \\
       --emod-params emod_config.json \\
       --output-dir ./calibration_output

2. Run calibration to fit compartmental model to targets:
   python -m compartmental_exploration.calibration_pipeline calibrate \\
       --targets calibration_targets.json \\
       --output-dir ./calibration_output

3. Full pipeline (generate targets + calibrate):
   python -m compartmental_exploration.calibration_pipeline full \\
       --emod-params emod_config.json \\
       --output-dir ./calibration_output

When EMOD parameters change, rerun this pipeline to recalibrate.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import asdict

from .emod_interface import (
    EMODMalariaParameters,
    EMODRunner,
    EMODScenario,
    CalibrationTargets,
    SEASONALITY_PROFILES,
    generate_calibration_scenarios,
)
from .calibration import (
    Calibrator,
    EMODCalibrationTargets,
    CALIBRATION_PARAMS,
    run_full_calibration_pipeline,
    create_example_targets,
)
from .parameters import Parameters


# =============================================================================
# TARGET GENERATION FROM EMOD
# =============================================================================

def generate_targets_from_emod(
    emod_params: EMODMalariaParameters,
    emod_executable: str,
    base_config: str,
    output_dir: str,
    eir_levels: List[float] = [5, 10, 25, 50, 100, 200],
    seasonality_profiles: List[str] = ["constant", "single_peak", "sahel"],
    include_interventions: bool = True,
    verbose: bool = True,
) -> EMODCalibrationTargets:
    """
    Generate calibration targets by running EMOD simulations.

    Args:
        emod_params: EMOD parameters to use
        emod_executable: Path to EMOD executable
        base_config: Path to base malaria config
        output_dir: Directory for simulation outputs
        eir_levels: Annual EIR levels to simulate
        seasonality_profiles: Seasonality patterns to include
        include_interventions: Whether to run intervention scenarios
        verbose: Print progress

    Returns:
        EMODCalibrationTargets with extracted outputs
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save EMOD params for reference
    emod_params_file = str(output_path / "emod_params.json")
    emod_params.save(emod_params_file)

    # Initialize runner
    runner = EMODRunner(
        emod_executable=emod_executable,
        base_config_path=base_config,
        working_dir=str(output_path / "simulations"),
    )

    # Generate scenarios
    scenarios = generate_calibration_scenarios(
        eir_levels=eir_levels,
        seasonality_profiles=seasonality_profiles,
        include_interventions=include_interventions,
    )

    if verbose:
        print(f"Running {len(scenarios)} EMOD scenarios...")

    # Initialize targets
    targets = EMODCalibrationTargets(emod_params_file=emod_params_file)

    # Run scenarios and extract outputs
    for i, scenario in enumerate(scenarios):
        if verbose:
            print(f"  [{i+1}/{len(scenarios)}] {scenario.name}...")

        # Setup and run
        scenario_dir = runner.setup_scenario(scenario, emod_params)
        success = runner.run_scenario(scenario_dir)

        if not success:
            if verbose:
                print(f"    FAILED - skipping")
            continue

        # Extract outputs
        outputs = runner.extract_outputs(scenario_dir)
        if outputs is None:
            if verbose:
                print(f"    No outputs - skipping")
            continue

        # Store in targets
        key = (scenario.target_eir, scenario.seasonality.name)

        if "baseline" in scenario.name:
            targets.prevalence_by_age[key] = outputs.get("prevalence_by_age", [])
            targets.incidence_by_age[key] = outputs.get("incidence_by_age", [])

            # Build EIR-prevalence curve
            if outputs.get("prevalence"):
                targets.eir_prevalence_curve.append(
                    (outputs.get("annual_eir", scenario.target_eir), outputs["prevalence"])
                )

            # Build EIR-incidence curve
            if outputs.get("clinical_incidence"):
                targets.eir_incidence_curve.append(
                    (outputs.get("annual_eir", scenario.target_eir), outputs["clinical_incidence"])
                )

        elif "itn" in scenario.name:
            # Compare to baseline to get effect size
            baseline_key = (scenario.target_eir, scenario.seasonality.name)
            if baseline_key in targets.prevalence_by_age:
                baseline_prev = sum(targets.prevalence_by_age[baseline_key]) / 4
                itn_prev = outputs.get("prevalence", baseline_prev)
                targets.itn_prevalence_reduction = 1 - itn_prev / baseline_prev

        elif "irs" in scenario.name:
            baseline_key = (scenario.target_eir, scenario.seasonality.name)
            if baseline_key in targets.prevalence_by_age:
                baseline_prev = sum(targets.prevalence_by_age[baseline_key]) / 4
                irs_prev = outputs.get("prevalence", baseline_prev)
                targets.irs_prevalence_reduction = 1 - irs_prev / baseline_prev

    # Sort curves by EIR
    targets.eir_prevalence_curve.sort(key=lambda x: x[0])
    targets.eir_incidence_curve.sort(key=lambda x: x[0])

    # Save targets
    targets_file = str(output_path / "calibration_targets.json")
    targets.save(targets_file)

    if verbose:
        print(f"\nTargets saved to: {targets_file}")
        print(f"  Prevalence scenarios: {len(targets.prevalence_by_age)}")
        print(f"  EIR-prevalence points: {len(targets.eir_prevalence_curve)}")
        if targets.itn_prevalence_reduction:
            print(f"  ITN effect: {targets.itn_prevalence_reduction:.1%} prevalence reduction")

    return targets


def generate_targets_without_emod(
    emod_params_file: str,
    output_dir: str,
    verbose: bool = True,
) -> EMODCalibrationTargets:
    """
    Generate synthetic calibration targets based on EMOD parameter values.

    This uses empirical relationships from published EMOD analyses
    to approximate what EMOD would produce, without actually running EMOD.

    Use this for quick iteration or when EMOD is not available.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load EMOD parameters
    emod_params = EMODMalariaParameters.load(emod_params_file)

    if verbose:
        print("Generating synthetic targets from EMOD parameters...")
        print(f"  Antibody_IRBC_Kill_Rate: {emod_params.Antibody_IRBC_Kill_Rate}")
        print(f"  Base_Gametocyte_Production_Rate: {emod_params.Base_Gametocyte_Production_Rate}")

    # Generate synthetic targets based on parameter values
    # These are rough approximations of EMOD behavior

    targets = EMODCalibrationTargets(emod_params_file=emod_params_file)

    # EIR-prevalence relationship
    # Based on: Smith et al. 2005, Beier et al. 1999, and EMOD validation studies
    # Shape depends on immunity parameters
    immunity_factor = emod_params.Antibody_IRBC_Kill_Rate / 1.5  # Normalized to default

    eir_levels = [1, 5, 10, 25, 50, 100, 200, 400]
    for eir in eir_levels:
        # Saturating function: prev = 1 - exp(-k * EIR^a)
        k = 0.05 / immunity_factor  # Higher immunity = lower prevalence
        a = 0.5
        prev = min(0.85, 1 - np.exp(-k * (eir ** a)))
        targets.eir_prevalence_curve.append((eir, prev))

        # Incidence follows similar pattern but peaks and declines at high EIR
        inc_base = 800 * (1 - np.exp(-0.02 * eir)) * np.exp(-0.002 * eir)
        targets.eir_incidence_curve.append((eir, inc_base))

    # Prevalence by age at different EIRs
    # Young children highest, then school-age, then adults
    age_factors_low_eir = [0.9, 1.2, 0.85, 0.6]   # Low transmission
    age_factors_high_eir = [0.85, 1.1, 0.95, 0.75]  # High transmission (more uniform)

    for eir in [10, 50, 200]:
        base_prev = dict(targets.eir_prevalence_curve).get(eir, 0.5)
        # Interpolate age factors
        t = min(1, eir / 100)  # 0 at low EIR, 1 at high
        age_factors = [
            (1-t) * age_factors_low_eir[i] + t * age_factors_high_eir[i]
            for i in range(4)
        ]
        age_prev = [base_prev * f for f in age_factors]
        targets.prevalence_by_age[(eir, "constant")] = age_prev

        # Clinical incidence by age (much higher in young children)
        base_inc = dict(targets.eir_incidence_curve).get(eir, 500)
        inc_factors = [2.5, 1.2, 0.5, 0.3]  # Strong age gradient
        age_inc = [base_inc * f / immunity_factor for f in inc_factors]
        targets.incidence_by_age[(eir, "constant")] = age_inc

    # Add seasonal scenarios
    for season in ["single_peak", "sahel"]:
        seasonality = SEASONALITY_PROFILES[season]
        avg_season = np.mean(seasonality.monthly_values)

        for eir in [50]:
            base_prev = dict(targets.eir_prevalence_curve).get(eir, 0.5)
            # Lower average transmission with seasonality
            seasonal_prev = [p * (0.8 + 0.2 * avg_season) for p in targets.prevalence_by_age.get((eir, "constant"), [0.5]*4)]
            targets.prevalence_by_age[(eir, season)] = seasonal_prev

    # Intervention effects (from literature)
    targets.itn_prevalence_reduction = 0.35 * immunity_factor
    targets.itn_incidence_reduction = 0.45 * immunity_factor
    targets.irs_prevalence_reduction = 0.25 * immunity_factor
    targets.irs_incidence_reduction = 0.35 * immunity_factor

    # Immunity buildup curve
    targets.immunity_buildup_curve = [
        (0, 0.0),
        (2, 0.1 / immunity_factor),
        (5, 0.25 / immunity_factor),
        (10, 0.4 / immunity_factor),
        (20, 0.55 / immunity_factor),
    ]

    # Save
    targets_file = str(output_path / "calibration_targets.json")
    targets.save(targets_file)

    if verbose:
        print(f"\nSynthetic targets saved to: {targets_file}")

    return targets


# =============================================================================
# CALIBRATION RUNNER
# =============================================================================

def run_calibration(
    targets_file: str,
    output_dir: str,
    priority: int = 2,
    maxiter: int = 100,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run calibration to fit compartmental model to targets.

    Args:
        targets_file: Path to calibration targets JSON
        output_dir: Directory for outputs
        priority: Which parameters to include (1=high only, 2=high+medium, 3=all)
        maxiter: Maximum optimization iterations
        verbose: Print progress

    Returns:
        Dictionary with calibration results
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load targets
    targets = EMODCalibrationTargets.load(targets_file)

    if verbose:
        print(f"Loaded targets from: {targets_file}")
        print(f"  EMOD params file: {targets.emod_params_file}")
        print(f"  Prevalence scenarios: {len(targets.prevalence_by_age)}")
        print(f"  EIR-prevalence points: {len(targets.eir_prevalence_curve)}")

    # Initialize calibrator
    calibrator = Calibrator(targets=targets)

    # Select parameters by priority
    calibrator.select_parameters(by_priority=priority)

    if verbose:
        print(f"\nCalibrating {len(calibrator.param_names)} parameters (priority <= {priority}):")
        for name in calibrator.param_names:
            p = CALIBRATION_PARAMS[name]
            print(f"  {name}: {p.description}")

    # Run calibration
    best_params = calibrator.calibrate(maxiter=maxiter, verbose=verbose)

    # Validate
    metrics = calibrator.validate(verbose=verbose)

    # Save results
    results_file = str(output_path / "calibration_results.json")
    calibrator.save(results_file)

    # Also save as a Parameters-compatible JSON
    params = calibrator.apply_to_params()
    params_file = str(output_path / "calibrated_parameters.json")
    with open(params_file, 'w') as f:
        json.dump(params.to_dict(), f, indent=2)

    if verbose:
        print(f"\nResults saved to: {results_file}")
        print(f"Parameters saved to: {params_file}")

    return {
        "objective": calibrator.best_objective,
        "parameters": best_params,
        "metrics": metrics,
        "results_file": results_file,
        "params_file": params_file,
    }


# =============================================================================
# FULL PIPELINE
# =============================================================================

def run_full_pipeline(
    emod_params_file: str,
    output_dir: str,
    use_emod: bool = False,
    emod_executable: Optional[str] = None,
    base_config: Optional[str] = None,
    priority: int = 2,
    maxiter: int = 100,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run the full calibration pipeline.

    Args:
        emod_params_file: Path to EMOD parameters JSON
        output_dir: Directory for all outputs
        use_emod: Whether to actually run EMOD (vs synthetic targets)
        emod_executable: Path to EMOD executable (if use_emod=True)
        base_config: Path to base config (if use_emod=True)
        priority: Parameter selection priority
        maxiter: Optimization iterations
        verbose: Print progress

    Returns:
        Dictionary with pipeline results
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("=" * 60)
        print("COMPARTMENTAL MODEL CALIBRATION PIPELINE")
        print("=" * 60)
        print(f"\nEMOD parameters: {emod_params_file}")
        print(f"Output directory: {output_dir}")
        print(f"Use EMOD: {use_emod}")

    # Step 1: Generate targets
    if verbose:
        print("\n" + "-" * 40)
        print("STEP 1: Generate calibration targets")
        print("-" * 40)

    if use_emod:
        if not emod_executable or not base_config:
            raise ValueError("Must provide emod_executable and base_config when use_emod=True")

        emod_params = EMODMalariaParameters.load(emod_params_file)
        targets = generate_targets_from_emod(
            emod_params=emod_params,
            emod_executable=emod_executable,
            base_config=base_config,
            output_dir=str(output_path / "emod_runs"),
            verbose=verbose,
        )
    else:
        targets = generate_targets_without_emod(
            emod_params_file=emod_params_file,
            output_dir=str(output_path),
            verbose=verbose,
        )

    targets_file = str(output_path / "calibration_targets.json")

    # Step 2: Run calibration
    if verbose:
        print("\n" + "-" * 40)
        print("STEP 2: Calibrate compartmental model")
        print("-" * 40)

    results = run_calibration(
        targets_file=targets_file,
        output_dir=str(output_path),
        priority=priority,
        maxiter=maxiter,
        verbose=verbose,
    )

    # Step 3: Summary
    if verbose:
        print("\n" + "-" * 40)
        print("PIPELINE COMPLETE")
        print("-" * 40)
        print(f"\nFinal objective: {results['objective']:.6f}")
        print(f"\nCalibrated parameters:")
        for name, value in results['parameters'].items():
            default = CALIBRATION_PARAMS[name].default
            pct_change = (value - default) / default * 100
            print(f"  {name}: {value:.4f} ({pct_change:+.1f}% from default)")
        print(f"\nOutput files:")
        print(f"  Targets: {targets_file}")
        print(f"  Results: {results['results_file']}")
        print(f"  Parameters: {results['params_file']}")

    return results


# =============================================================================
# COMMAND LINE INTERFACE
# =============================================================================

def main():
    """Command line interface."""
    import numpy as np  # Import here to allow module import without numpy

    parser = argparse.ArgumentParser(
        description="Calibration pipeline for compartmental malaria model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Generate targets command
    gen_parser = subparsers.add_parser("generate", help="Generate calibration targets")
    gen_parser.add_argument("--emod-params", required=True, help="EMOD parameters JSON")
    gen_parser.add_argument("--output-dir", default="./calibration_output", help="Output directory")
    gen_parser.add_argument("--use-emod", action="store_true", help="Actually run EMOD")
    gen_parser.add_argument("--emod-exe", help="Path to EMOD executable")
    gen_parser.add_argument("--base-config", help="Path to base malaria config")

    # Calibrate command
    cal_parser = subparsers.add_parser("calibrate", help="Run calibration on targets")
    cal_parser.add_argument("--targets", required=True, help="Calibration targets JSON")
    cal_parser.add_argument("--output-dir", default="./calibration_output", help="Output directory")
    cal_parser.add_argument("--priority", type=int, default=2, help="Parameter priority (1-3)")
    cal_parser.add_argument("--maxiter", type=int, default=100, help="Max iterations")

    # Full pipeline command
    full_parser = subparsers.add_parser("full", help="Run full pipeline")
    full_parser.add_argument("--emod-params", required=True, help="EMOD parameters JSON")
    full_parser.add_argument("--output-dir", default="./calibration_output", help="Output directory")
    full_parser.add_argument("--use-emod", action="store_true", help="Actually run EMOD")
    full_parser.add_argument("--emod-exe", help="Path to EMOD executable")
    full_parser.add_argument("--base-config", help="Path to base malaria config")
    full_parser.add_argument("--priority", type=int, default=2, help="Parameter priority (1-3)")
    full_parser.add_argument("--maxiter", type=int, default=100, help="Max iterations")

    # Create example command
    example_parser = subparsers.add_parser("example", help="Create example EMOD params file")
    example_parser.add_argument("--output", default="emod_defaults.json", help="Output file")

    args = parser.parse_args()

    if args.command == "generate":
        if args.use_emod:
            emod_params = EMODMalariaParameters.load(args.emod_params)
            generate_targets_from_emod(
                emod_params=emod_params,
                emod_executable=args.emod_exe,
                base_config=args.base_config,
                output_dir=args.output_dir,
            )
        else:
            generate_targets_without_emod(
                emod_params_file=args.emod_params,
                output_dir=args.output_dir,
            )

    elif args.command == "calibrate":
        run_calibration(
            targets_file=args.targets,
            output_dir=args.output_dir,
            priority=args.priority,
            maxiter=args.maxiter,
        )

    elif args.command == "full":
        run_full_pipeline(
            emod_params_file=args.emod_params,
            output_dir=args.output_dir,
            use_emod=args.use_emod,
            emod_executable=args.emod_exe,
            base_config=args.base_config,
            priority=args.priority,
            maxiter=args.maxiter,
        )

    elif args.command == "example":
        params = EMODMalariaParameters()
        params.save(args.output)
        print(f"Example EMOD parameters saved to: {args.output}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
