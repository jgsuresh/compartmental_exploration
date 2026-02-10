"""
Visualization of calibration results vs emodlib targets.

Creates a 2x2 figure:
1. EIR-Prevalence curves (true + RDT, targets vs baseline vs calibrated)
2. Prevalence by age (grouped bars per EIR scenario)
3. Mean immunity by age (lines per EIR scenario, target vs calibrated)
4. Loss history (loss vs iteration)

Usage:
    python -m compartmental_exploration.visualize_calibration [--targets] [--calib] [--output]
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any, Optional

from .parameters import Parameters
from .run_calibration import (
    load_targets,
    targets_to_arrays,
    run_model_at_eir,
    apply_calibrated_params,
)
from .calibration_autodiff import DEFAULT_PARAM_SPECS


def _resolve_path(user_path: str, default_filename: str) -> Path:
    """Resolve a file path, searching cwd then script dir."""
    p = Path(user_path)
    if p.exists():
        return p
    # Try relative to cwd
    cwd_path = Path.cwd() / user_path
    if cwd_path.exists():
        return cwd_path
    # Try relative to script dir
    script_path = Path(__file__).parent / user_path
    if script_path.exists():
        return script_path
    # Try default filename relative to script dir
    default_path = Path(__file__).parent / default_filename
    if default_path.exists():
        return default_path
    # Return original for error message
    return p


def load_calibration_results(calib_file: str) -> Dict[str, Any]:
    """Load calibration results from new-format JSON.

    Expected keys: calibrated_parameters, loss_history,
    baseline_metrics, post_calibration_metrics, settings.
    """
    with open(calib_file, 'r') as f:
        data = json.load(f)

    # Support both new format (calibrated_parameters) and old (parameters)
    if "calibrated_parameters" not in data and "parameters" in data:
        data["calibrated_parameters"] = data["parameters"]

    return data


def plot_eir_prevalence(ax, targets: Dict[str, np.ndarray],
                        baseline_params: Parameters,
                        calibrated_params: Parameters) -> None:
    """Panel 1: EIR-Prevalence curves (true + RDT)."""
    eirs = targets["eirs"]

    # Target scatter
    for i, eir in enumerate(eirs):
        true_prev = np.mean(targets["true_prev"][i])
        rdt_prev = np.mean(targets["rdt_prev"][i])
        kw = {}
        if i == 0:
            kw = {"label": "Target: True prev"}
        ax.scatter(eir, true_prev, s=80, marker='o', c='blue', zorder=5, **kw)
        kw = {}
        if i == 0:
            kw = {"label": "Target: RDT prev"}
        ax.scatter(eir, rdt_prev, s=80, marker='s', c='green', zorder=5, **kw)

    # Model curves (run at target EIRs + some extras for smooth line)
    eir_range = sorted(set(list(eirs) + [1, 2, 5, 10, 20, 50, 100, 200, 400]))

    for params, style, label_suffix in [
        (baseline_params, '--', 'Baseline'),
        (calibrated_params, '-', 'Calibrated'),
    ]:
        model_eirs = []
        model_true = []
        model_rdt = []
        for eir in eir_range:
            try:
                out = run_model_at_eir(params, float(eir))
                model_eirs.append(eir)
                model_true.append(np.mean(out["true_prevalence_by_age"]))
                model_rdt.append(np.mean(out["rdt_prevalence_by_age"]))
            except Exception as e:
                print(f"  Warning: EIR {eir} failed: {e}")

        if model_eirs:
            ax.plot(model_eirs, model_true, f'b{style}', linewidth=2,
                    label=f'{label_suffix}: True prev')
            ax.plot(model_eirs, model_rdt, f'g{style}', linewidth=2,
                    label=f'{label_suffix}: RDT prev')

    ax.set_xscale('log')
    ax.set_xlabel('Annual EIR (log scale)')
    ax.set_ylabel('Prevalence (age-averaged)')
    ax.set_title('EIR-Prevalence Relationship', fontweight='bold')
    ax.legend(fontsize=7, loc='lower right')
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)


def plot_prevalence_by_age(ax, targets: Dict[str, np.ndarray],
                           calibrated_params: Parameters) -> None:
    """Panel 2: Prevalence by age, grouped bars per EIR scenario."""
    eirs = targets["eirs"]
    n_scenarios = len(eirs)
    age_labels = ['<5', '5-15', '15-50', '50+']
    n_ages = 4

    # Layout: group by age, sub-grouped by EIR scenario
    # For each EIR: 4 bars (target true, calib true, target RDT, calib RDT)
    bar_width = 0.18
    colors_true = plt.cm.Blues(np.linspace(0.4, 0.9, n_scenarios))
    colors_rdt = plt.cm.Greens(np.linspace(0.4, 0.9, n_scenarios))

    x = np.arange(n_ages)
    group_width = (n_scenarios * 2 + 1) * bar_width

    for i, eir in enumerate(eirs):
        out = run_model_at_eir(calibrated_params, float(eir))

        # Target bars
        offset_t = (i - n_scenarios / 2) * bar_width
        label_t = f'Target EIR={eir:.0f}' if i < 3 else None
        ax.bar(x + offset_t, targets["true_prev"][i], bar_width * 0.9,
               color=colors_true[i], alpha=0.8, label=label_t)

        # Calibrated bars (hatched)
        offset_c = offset_t + n_scenarios * bar_width
        label_c = f'Calib EIR={eir:.0f}' if i < 3 else None
        ax.bar(x + offset_c, out["true_prevalence_by_age"], bar_width * 0.9,
               color=colors_true[i], alpha=0.4, hatch='//', label=label_c)

    ax.set_xticks(x + (n_scenarios - 1) * bar_width / 2)
    ax.set_xticklabels(age_labels)
    ax.set_ylabel('True Prevalence')
    ax.set_title('Prevalence by Age Group', fontweight='bold')
    ax.legend(fontsize=6, loc='upper right', ncol=2)
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis='y')


def plot_mean_immunity_by_age(ax, targets: Dict[str, np.ndarray],
                              calibrated_params: Parameters) -> None:
    """Panel 3: Mean immunity by age, lines per EIR scenario."""
    eirs = targets["eirs"]
    age_labels = ['<5', '5-15', '15-50', '50+']
    x = np.arange(4)
    cmap = plt.cm.viridis(np.linspace(0.2, 0.9, len(eirs)))

    for i, eir in enumerate(eirs):
        color = cmap[i]
        # Target (solid)
        ax.plot(x, targets["mean_immunity"][i], 'o-', color=color, linewidth=2,
                markersize=6, label=f'Target EIR={eir:.0f}')
        # Calibrated model (dashed)
        out = run_model_at_eir(calibrated_params, float(eir))
        ax.plot(x, out["mean_immunity_by_age"], 's--', color=color, linewidth=2,
                markersize=5, alpha=0.7, label=f'Calib EIR={eir:.0f}')

    ax.set_xticks(x)
    ax.set_xticklabels(age_labels)
    ax.set_ylabel('Mean Immunity (normalized)')
    ax.set_title('Mean Immunity by Age', fontweight='bold')
    ax.legend(fontsize=6, loc='upper left', ncol=2)
    ax.set_ylim(0, None)
    ax.grid(True, alpha=0.3)


def plot_loss_history(ax, loss_history: list) -> None:
    """Panel 4: Loss vs iteration."""
    if not loss_history:
        ax.text(0.5, 0.5, 'No loss history available',
                ha='center', va='center', transform=ax.transAxes)
        return

    iterations = np.arange(1, len(loss_history) + 1)
    ax.plot(iterations, loss_history, 'b-', linewidth=1.5)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Loss')
    ax.set_title('Calibration Loss History', fontweight='bold')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

    # Annotate final loss
    final_loss = loss_history[-1]
    ax.annotate(f'Final: {final_loss:.6f}',
                xy=(len(loss_history), final_loss),
                xytext=(len(loss_history) * 0.6, final_loss * 2),
                fontsize=9, ha='center',
                arrowprops=dict(arrowstyle='->', color='gray'))


def generate_validation_plots(targets_file: str, calib_file: str,
                              output_file: str) -> None:
    """Generate 2x2 validation figure."""
    # Load targets
    scenarios, metadata = load_targets(targets_file)
    targets = targets_to_arrays(scenarios)
    print(f"Loaded {len(targets['eirs'])} EIR levels: {list(targets['eirs'])}")

    # Load calibration results
    calib_results = load_calibration_results(calib_file)
    calibrated = calib_results["calibrated_parameters"]
    loss_history = calib_results.get("loss_history", [])
    print(f"Loaded {len(calibrated)} calibrated parameters")

    # Build baseline and calibrated parameter sets
    baseline_params = Parameters()
    calibrated_params = apply_calibrated_params(baseline_params, calibrated)

    # Create 2x2 figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    print("Plotting EIR-Prevalence curves...")
    plot_eir_prevalence(axes[0, 0], targets, baseline_params, calibrated_params)

    print("Plotting prevalence by age...")
    plot_prevalence_by_age(axes[0, 1], targets, calibrated_params)

    print("Plotting mean immunity by age...")
    plot_mean_immunity_by_age(axes[1, 0], targets, calibrated_params)

    print("Plotting loss history...")
    plot_loss_history(axes[1, 1], loss_history)

    # Suptitle
    fig.suptitle('Calibration Validation', fontsize=14, fontweight='bold', y=0.98)

    # Parameter summary text
    calib_text = "Calibrated parameters:\n"
    for name, value in calibrated.items():
        spec = DEFAULT_PARAM_SPECS.get(name)
        default_str = f" (def={spec.default:.4f})" if spec else ""
        calib_text += f"  {name}: {value:.4f}{default_str}\n"

    fig.text(0.01, 0.01, calib_text, fontsize=6, family='monospace',
             verticalalignment='bottom',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout(rect=[0, 0.08, 1, 0.96])

    # Save
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved to: {output_file}")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description='Visualize calibration results vs emodlib targets')
    parser.add_argument('--targets', type=str,
                        default='emod_targets_age_biting.json',
                        help='Path to targets file')
    parser.add_argument('--calib', type=str,
                        default='calibration_output/calibration_results.json',
                        help='Path to calibration results file')
    parser.add_argument('--output', type=str,
                        default='calibration_output/validation_plots.png',
                        help='Path for output figure')

    args = parser.parse_args()

    targets_file = str(_resolve_path(args.targets, 'emod_targets_age_biting.json'))
    calib_file = str(_resolve_path(args.calib, 'calibration_output/calibration_results.json'))

    # Resolve output path relative to script dir (keep everything in package)
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = Path(__file__).parent / output_path
    output_file = str(output_path)

    print(f"Targets: {targets_file}")
    print(f"Calibration: {calib_file}")
    print(f"Output: {output_file}")

    generate_validation_plots(targets_file, calib_file, output_file)


if __name__ == "__main__":
    main()
