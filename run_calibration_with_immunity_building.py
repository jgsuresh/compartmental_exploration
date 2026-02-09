"""
Calibration run including immunity building parameters.

This calibrates both the existing parameters and the new immunity building
parameters (immunity_build_rate, moi_immunity_mult) to fit age-prevalence data.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

from .parameters import Parameters
from .model_jax import params_to_jax
from .calibration_autodiff import (
    calibrate_with_autodiff,
    calibrate_with_restarts,
    DEFAULT_PARAM_SPECS,
    IMMUNITY_PARAMS,
    IMMUNITY_BUILD_PARAMS,
    INFECTIOUSNESS_PARAMS,
    update_jax_params,
    INTEGRATOR_EULER,
)
from .dynamics_jax_vectorized import (
    compute_prevalence_by_age_vectorized,
    compute_detected_prevalence_by_age_vectorized,
)
from .core_jax import initialize_state_jax
import jax.numpy as jnp


def create_realistic_targets():
    """
    Create realistic calibration targets based on typical malaria epidemiology.

    Key patterns to capture:
    - Prevalence increases with EIR
    - Children have higher prevalence than adults (less immunity)
    - Peak prevalence in 5-15 age group
    - Adults show lower prevalence due to acquired immunity
    """
    # EIR scenarios (infectious bites per person per year)
    eirs = np.array([5, 10, 20, 50, 100, 200])

    # Target RDT prevalence by age group [<5, 5-15, 15-50, 50+]
    # Based on typical patterns from endemic areas
    target_prevalences = np.array([
        # EIR=5 (low transmission)
        [0.08, 0.12, 0.06, 0.04],
        # EIR=10
        [0.15, 0.22, 0.12, 0.08],
        # EIR=20
        [0.25, 0.35, 0.20, 0.14],
        # EIR=50 (moderate-high)
        [0.40, 0.55, 0.32, 0.22],
        # EIR=100 (high)
        [0.50, 0.65, 0.40, 0.28],
        # EIR=200 (very high)
        [0.55, 0.70, 0.45, 0.32],
    ])

    return eirs, target_prevalences


def run_calibration_baseline():
    """Run calibration with baseline parameters (no immunity building params)."""
    print("=" * 60)
    print("BASELINE CALIBRATION (without immunity building parameters)")
    print("=" * 60)

    params = Parameters()
    base_jax_params = params_to_jax(params, target_eir=50.0)

    eirs, target_prevs = create_realistic_targets()

    # Baseline parameters to calibrate
    param_names = [
        "immunity_protection_M",
        "immunity_protection_H",
        "immunity_clearance_mult_M",
        "immunity_clearance_mult_H",
        "immunity_wane_rate",
        "base_clearance_rate",
        "infectiousness_early_L",
        "infectiousness_late_L",
    ]

    print(f"\nCalibrating {len(param_names)} parameters:")
    for name in param_names:
        spec = DEFAULT_PARAM_SPECS[name]
        print(f"  {name}: [{spec.lower:.4f}, {spec.upper:.4f}], default={spec.default:.4f}")

    result = calibrate_with_autodiff(
        base_jax_params=base_jax_params,
        target_eirs=eirs,
        target_prevalences=target_prevs,
        param_names=param_names,
        n_iterations=300,
        learning_rate=0.02,
        patience=50,
        verbose=True,
        integrator=INTEGRATOR_EULER,
        years=15,
        dt=2.0,
        use_rdt_prevalence=True,
    )

    return result, param_names


def run_calibration_with_immunity_building():
    """Run calibration including immunity building parameters."""
    print("\n" + "=" * 60)
    print("EXTENDED CALIBRATION (with immunity building parameters)")
    print("=" * 60)

    params = Parameters()
    base_jax_params = params_to_jax(params, target_eir=50.0)

    eirs, target_prevs = create_realistic_targets()

    # Extended parameters including immunity building
    param_names = [
        # Immunity protection and clearance
        "immunity_protection_M",
        "immunity_protection_H",
        "immunity_clearance_mult_M",
        "immunity_clearance_mult_H",
        # Immunity dynamics
        "immunity_wane_rate",
        "immunity_build_rate",  # NEW
        # MOI effect on immunity building
        "moi_immunity_mult_0",  # NEW
        "moi_immunity_mult_1",  # NEW
        "moi_immunity_mult_2",  # NEW
        # Infection parameters
        "base_clearance_rate",
        "infectiousness_early_L",
        "infectiousness_late_L",
    ]

    print(f"\nCalibrating {len(param_names)} parameters:")
    for name in param_names:
        spec = DEFAULT_PARAM_SPECS[name]
        print(f"  {name}: [{spec.lower:.4f}, {spec.upper:.4f}], default={spec.default:.4f}")

    result = calibrate_with_autodiff(
        base_jax_params=base_jax_params,
        target_eirs=eirs,
        target_prevalences=target_prevs,
        param_names=param_names,
        n_iterations=400,
        learning_rate=0.02,
        patience=60,
        verbose=True,
        integrator=INTEGRATOR_EULER,
        years=15,
        dt=2.0,
        use_rdt_prevalence=True,
    )

    return result, param_names


def evaluate_fit(result, param_names, label=""):
    """Evaluate calibration fit and return model predictions."""
    params = Parameters()
    base_jax_params = params_to_jax(params, target_eir=50.0)

    # Update with calibrated values
    param_specs = [DEFAULT_PARAM_SPECS[name] for name in param_names]
    param_vector = jnp.array([result.params[name] for name in param_names])
    calibrated_params = update_jax_params(base_jax_params, param_vector, param_specs)

    eirs, target_prevs = create_realistic_targets()

    # Run model for each EIR
    model_prevs = []
    from .calibration_autodiff import run_single_scenario_euler

    for eir in eirs:
        final_state = run_single_scenario_euler(
            calibrated_params, eir, years=15, dt=2.0, population=10000.0
        )
        prev = compute_detected_prevalence_by_age_vectorized(final_state, calibrated_params)
        model_prevs.append(np.array(prev))

    model_prevs = np.array(model_prevs)

    # Compute errors
    mse = np.mean((model_prevs - target_prevs) ** 2)
    mae = np.mean(np.abs(model_prevs - target_prevs))

    print(f"\n{label} Fit Metrics:")
    print(f"  MSE: {mse:.6f}")
    print(f"  MAE: {mae:.4f}")
    print(f"  Final loss: {result.loss:.6f}")

    return eirs, target_prevs, model_prevs


def plot_comparison(
    baseline_result, baseline_params,
    extended_result, extended_params,
    save_path=None
):
    """Plot comparison of baseline vs extended calibration."""

    # Get predictions from both
    eirs, targets, baseline_preds = evaluate_fit(
        baseline_result, baseline_params, "Baseline"
    )
    _, _, extended_preds = evaluate_fit(
        extended_result, extended_params, "Extended"
    )

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    age_labels = ['<5 years', '5-15 years', '15-50 years', '50+ years']
    colors = ['#e74c3c', '#3498db', '#27ae60', '#9b59b6']

    # Plot for each EIR
    for idx, (eir, ax) in enumerate(zip(eirs, axes.flat)):
        x = np.arange(4)
        width = 0.25

        # Target
        ax.bar(x - width, targets[idx], width, label='Target', color='black', alpha=0.7)
        # Baseline
        ax.bar(x, baseline_preds[idx], width, label='Baseline', color='#3498db', alpha=0.7)
        # Extended
        ax.bar(x + width, extended_preds[idx], width, label='Extended', color='#27ae60', alpha=0.7)

        ax.set_xlabel('Age Group')
        ax.set_ylabel('RDT Prevalence')
        ax.set_title(f'EIR = {eir}')
        ax.set_xticks(x)
        ax.set_xticklabels(age_labels, rotation=45, ha='right')
        ax.set_ylim(0, 0.85)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('Calibration Comparison: Baseline vs With Immunity Building',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nSaved comparison plot to {save_path}")

    plt.show()
    return fig


def plot_age_prevalence_curves(
    baseline_result, baseline_params,
    extended_result, extended_params,
    save_path=None
):
    """Plot age-prevalence curves showing the characteristic peak pattern."""

    eirs, targets, baseline_preds = evaluate_fit(
        baseline_result, baseline_params, "Baseline (for plot)"
    )
    _, _, extended_preds = evaluate_fit(
        extended_result, extended_params, "Extended (for plot)"
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    age_midpoints = [2.5, 10, 32.5, 75]
    eir_colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(eirs)))

    # Baseline
    ax1 = axes[0]
    for idx, (eir, color) in enumerate(zip(eirs, eir_colors)):
        ax1.plot(age_midpoints, targets[idx], 'o--', color=color, alpha=0.5, markersize=8)
        ax1.plot(age_midpoints, baseline_preds[idx], 's-', color=color,
                 label=f'EIR={eir}', linewidth=2, markersize=6)
    ax1.set_xlabel('Age (years)', fontsize=11)
    ax1.set_ylabel('RDT Prevalence', fontsize=11)
    ax1.set_title('Baseline Calibration\n(without immunity building)', fontsize=12)
    ax1.legend(title='Annual EIR', loc='upper right')
    ax1.set_xlim(0, 80)
    ax1.set_ylim(0, 0.85)
    ax1.grid(True, alpha=0.3)
    ax1.annotate('Dashed = Target\nSolid = Model', xy=(60, 0.75), fontsize=9,
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Extended
    ax2 = axes[1]
    for idx, (eir, color) in enumerate(zip(eirs, eir_colors)):
        ax2.plot(age_midpoints, targets[idx], 'o--', color=color, alpha=0.5, markersize=8)
        ax2.plot(age_midpoints, extended_preds[idx], 's-', color=color,
                 label=f'EIR={eir}', linewidth=2, markersize=6)
    ax2.set_xlabel('Age (years)', fontsize=11)
    ax2.set_ylabel('RDT Prevalence', fontsize=11)
    ax2.set_title('Extended Calibration\n(with immunity building)', fontsize=12)
    ax2.legend(title='Annual EIR', loc='upper right')
    ax2.set_xlim(0, 80)
    ax2.set_ylim(0, 0.85)
    ax2.grid(True, alpha=0.3)
    ax2.annotate('Dashed = Target\nSolid = Model', xy=(60, 0.75), fontsize=9,
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nSaved age-prevalence plot to {save_path}")

    plt.show()
    return fig


def print_parameter_comparison(baseline_result, extended_result):
    """Print side-by-side parameter comparison."""
    print("\n" + "=" * 60)
    print("PARAMETER COMPARISON")
    print("=" * 60)

    # Common parameters
    common_params = [
        "immunity_protection_M",
        "immunity_protection_H",
        "immunity_clearance_mult_M",
        "immunity_clearance_mult_H",
        "immunity_wane_rate",
        "base_clearance_rate",
        "infectiousness_early_L",
        "infectiousness_late_L",
    ]

    print(f"\n{'Parameter':<30} {'Default':>10} {'Baseline':>10} {'Extended':>10}")
    print("-" * 62)

    for name in common_params:
        spec = DEFAULT_PARAM_SPECS[name]
        baseline_val = baseline_result.params.get(name, spec.default)
        extended_val = extended_result.params.get(name, spec.default)
        print(f"{name:<30} {spec.default:>10.4f} {baseline_val:>10.4f} {extended_val:>10.4f}")

    # New parameters (only in extended)
    print("\n--- New Immunity Building Parameters ---")
    new_params = ["immunity_build_rate", "moi_immunity_mult_0", "moi_immunity_mult_1", "moi_immunity_mult_2"]
    for name in new_params:
        spec = DEFAULT_PARAM_SPECS[name]
        extended_val = extended_result.params.get(name, spec.default)
        print(f"{name:<30} {spec.default:>10.4f} {'N/A':>10} {extended_val:>10.4f}")

    print("\n" + "-" * 62)
    print(f"{'Final Loss':<30} {'':<10} {baseline_result.loss:>10.6f} {extended_result.loss:>10.6f}")
    improvement = (baseline_result.loss - extended_result.loss) / baseline_result.loss * 100
    print(f"{'Loss Improvement':<30} {'':<10} {'':<10} {improvement:>9.1f}%")


def main():
    """Run full calibration comparison."""
    print("=" * 60)
    print("CALIBRATION WITH IMMUNITY BUILDING PARAMETERS")
    print("=" * 60)
    print("\nThis script compares calibration with and without the new")
    print("immunity building parameters (immunity_build_rate, moi_immunity_mult).")
    print()

    output_dir = Path(__file__).parent

    # Run baseline calibration
    baseline_result, baseline_params = run_calibration_baseline()

    # Run extended calibration with immunity building
    extended_result, extended_params = run_calibration_with_immunity_building()

    # Print comparison
    print_parameter_comparison(baseline_result, extended_result)

    # Plot comparisons
    print("\nGenerating comparison plots...")

    plot_comparison(
        baseline_result, baseline_params,
        extended_result, extended_params,
        save_path=output_dir / "calibration_comparison_bars.png"
    )

    plot_age_prevalence_curves(
        baseline_result, baseline_params,
        extended_result, extended_params,
        save_path=output_dir / "calibration_age_prevalence.png"
    )

    print("\n" + "=" * 60)
    print("CALIBRATION COMPLETE")
    print("=" * 60)

    return baseline_result, extended_result


if __name__ == "__main__":
    baseline, extended = main()
