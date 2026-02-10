"""
Visualization script for comparing compartmental model outputs with emodlib targets.

Creates plots showing:
1. EIR-Prevalence curves
2. Prevalence by age (per EIR scenario)
3. Immunity distribution by age
4. Model trajectory during equilibration
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

from .model_jax import CompartmentalMalariaModelJAX
from .parameters import Parameters
from .calibration import set_param_value, CALIBRATION_PARAMS
from .core_jax import N_AGES, get_vector_indices
from .dynamics_jax_vectorized import (
    compute_prevalence_vectorized,
    compute_prevalence_by_age_vectorized,
    compute_detected_prevalence_by_age_vectorized,
    compute_immunity_distribution_by_age_vectorized,
    _reshape_human_state,
)


def load_emodlib_targets(targets_file: str) -> Dict[str, Any]:
    """Load emodlib targets from JSON file."""
    with open(targets_file, 'r') as f:
        return json.load(f)


def load_calibration_results(results_file: str) -> Dict[str, Any]:
    """Load calibration results from JSON file."""
    with open(results_file, 'r') as f:
        return json.load(f)


def create_calibrated_params(calib_results: Dict[str, Any]) -> Parameters:
    """Create Parameters object with calibrated values."""
    params = Parameters()
    for name, value in calib_results.get("parameters", {}).items():
        if name in CALIBRATION_PARAMS:
            set_param_value(params, CALIBRATION_PARAMS[name].attr_path, value)
    return params


def run_model_at_eir(
    params: Parameters,
    target_eir: float,
    years: int = 30,
    return_trajectory: bool = False
) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
    """
    Run compartmental model to equilibrium at specified EIR.

    Args:
        params: Model parameters
        target_eir: Target annual EIR
        years: Years to run
        return_trajectory: If True, return full time series

    Returns:
        Final state (numpy array) and optionally trajectory outputs
    """
    import jax.numpy as jnp

    params_copy = Parameters(**params.to_dict())
    model = CompartmentalMalariaModelJAX(params_copy)
    model.initialize(initial_prevalence=0.2, target_eir=target_eir)

    if return_trajectory:
        outputs = model.run(duration_days=years * 365, dt_output=30)
        return np.array(model.state), outputs
    else:
        model.run_to_equilibrium(years=years, target_eir=target_eir)
        return np.array(model.state), None


def extract_model_outputs(state: np.ndarray, params: Parameters) -> Dict[str, Any]:
    """Extract relevant outputs from model state."""
    import jax.numpy as jnp
    from .model_jax import params_to_jax
    from .core_jax import compute_eir_jax, N_MOI

    state_jax = jnp.array(state)
    n_immunity = params.n_immunity
    jax_params = params_to_jax(params, target_eir=50.0)

    prevalence = float(compute_prevalence_vectorized(state_jax, n_immunity))
    prev_by_age = compute_prevalence_by_age_vectorized(state_jax, n_immunity)
    det_prev_by_age = compute_detected_prevalence_by_age_vectorized(state_jax, jax_params)
    eir_daily = float(compute_eir_jax(state_jax, params.biting_rate, n_immunity))

    # Immunity distribution: fraction of population at each immunity level
    imm_dist = compute_immunity_distribution_by_age_vectorized(state_jax, n_immunity)
    # Average across ages (population-weighted)
    S, I_E, I_L = _reshape_human_state(state_jax, n_immunity)
    N_age = np.array(S.sum(axis=1) + I_E.sum(axis=(1, 2)) + I_L.sum(axis=(1, 2)))
    total_pop = N_age.sum()
    imm_avg = np.zeros(n_immunity)
    if total_pop > 0:
        for a in range(N_AGES):
            imm_avg += np.array(imm_dist[a]) * N_age[a]
        imm_avg /= total_pop

    return {
        "prevalence": prevalence,
        "prevalence_by_age": [float(prev_by_age[i]) for i in range(N_AGES)],
        "detected_prevalence": float(np.sum(np.array(det_prev_by_age) * N_age) / total_pop) if total_pop > 0 else 0.0,
        "detected_prevalence_by_age": [float(det_prev_by_age[i]) for i in range(N_AGES)],
        "eir": eir_daily * 365,
        "immunity_distribution": list(imm_avg),
        "clinical_incidence": 0.0,
    }


def compute_model_prevalence_by_age_immunity(
    state: np.ndarray, params: Parameters
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute prevalence, population, and immunity distribution by age and immunity level.

    Supports variable n_immunity via core_jax index helpers.

    Returns:
        prev_by_ai: Prevalence [n_ages x n_immunity]
        pop_by_ai: Population counts [n_ages x n_immunity]
        imm_by_age: Immunity distribution [n_ages x n_immunity]
    """
    import jax.numpy as jnp

    n_immunity = params.n_immunity
    state_jax = jnp.array(state)
    S, I_E, I_L = _reshape_human_state(state_jax, n_immunity)
    S_np = np.array(S)
    I_E_np = np.array(I_E)
    I_L_np = np.array(I_L)

    # Population by (age, immunity): S + sum_moi(I_E) + sum_moi(I_L)
    pop_by_ai = S_np + I_E_np.sum(axis=2) + I_L_np.sum(axis=2)  # (N_AGES, n_immunity)
    infected_by_ai = I_E_np.sum(axis=2) + I_L_np.sum(axis=2)

    prev_by_ai = np.zeros((N_AGES, n_immunity))
    mask = pop_by_ai > 0
    prev_by_ai[mask] = infected_by_ai[mask] / pop_by_ai[mask]

    # Immunity distribution by age
    imm_by_age = np.zeros((N_AGES, n_immunity))
    age_totals = pop_by_ai.sum(axis=1, keepdims=True)
    age_mask = age_totals > 0
    # Broadcast division
    for a in range(N_AGES):
        if age_totals[a, 0] > 0:
            imm_by_age[a, :] = pop_by_ai[a, :] / age_totals[a, 0]

    return prev_by_ai, pop_by_ai, imm_by_age


def plot_eir_prevalence_curve(
    targets: Dict[str, Any],
    params: Parameters,
    ax: plt.Axes,
    eir_range: Optional[List[float]] = None
) -> None:
    """Plot EIR-prevalence curve comparing emodlib targets and model predictions."""
    if eir_range is None:
        eir_range = [1, 2, 5, 10, 20, 50, 100, 200]

    # Extract target points
    target_eirs = []
    target_prevs = []
    target_rdt_prevs = []
    target_clin_prevs = []

    for scenario_name, data in targets.items():
        eir = data["overall"]["annual_eir"]
        target_eirs.append(eir)
        target_prevs.append(data["overall"]["prevalence"])
        target_rdt_prevs.append(data["overall"]["rdt_prevalence"])
        target_clin_prevs.append(data["overall"]["clinical_prevalence"])

    # Run model at various EIR levels
    model_eirs = []
    model_prevs = []
    model_rdt_prevs = []

    for target_eir in eir_range:
        try:
            state, _ = run_model_at_eir(params, target_eir, years=30)
            outputs = extract_model_outputs(state, params)
            model_eirs.append(outputs["eir"])
            model_prevs.append(outputs["prevalence"])
            model_rdt_prevs.append(outputs["detected_prevalence"])
        except Exception as e:
            print(f"Error at EIR {target_eir}: {e}")

    # Plot
    ax.scatter(target_eirs, target_prevs, s=100, marker='o', c='blue',
               label='emodlib: True prevalence', zorder=5)
    ax.scatter(target_eirs, target_rdt_prevs, s=100, marker='s', c='green',
               label='emodlib: RDT+ prevalence', zorder=5)
    ax.scatter(target_eirs, target_clin_prevs, s=100, marker='^', c='red',
               label='emodlib: Clinical prevalence', zorder=5)

    if model_eirs:
        ax.plot(model_eirs, model_prevs, 'b-', linewidth=2,
                label='Model: True prevalence')
        ax.plot(model_eirs, model_rdt_prevs, 'g--', linewidth=2,
                label='Model: RDT+ prevalence')

    ax.set_xscale('log')
    ax.set_xlabel('Annual EIR (log scale)', fontsize=11)
    ax.set_ylabel('Prevalence', fontsize=11)
    ax.set_title('EIR-Prevalence Relationship', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='lower right')
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)


def plot_prevalence_by_age(
    targets: Dict[str, Any],
    params: Parameters,
    axes: List[plt.Axes]
) -> None:
    """Plot prevalence by age for each EIR scenario."""
    age_labels = ['0-5', '5-15', '15-50', '50+']
    x = np.arange(len(age_labels))
    width = 0.25

    for idx, (scenario_name, data) in enumerate(targets.items()):
        if idx >= len(axes):
            break

        ax = axes[idx]
        eir = data["overall"]["annual_eir"]

        # Extract emodlib targets (weighted average across immunity levels)
        pop_by_ai = np.array(data["population_by_age_imm"])
        true_prev_by_ai = np.array(data["true_prevalence"])
        rdt_prev_by_ai = np.array(data["rdt_prevalence"])

        emod_true = []
        emod_rdt = []
        for a in range(4):
            total_pop = np.sum(pop_by_ai[a])
            if total_pop > 0:
                emod_true.append(np.sum(true_prev_by_ai[a] * pop_by_ai[a]) / total_pop)
                emod_rdt.append(np.sum(rdt_prev_by_ai[a] * pop_by_ai[a]) / total_pop)
            else:
                emod_true.append(0)
                emod_rdt.append(0)

        # Run model
        try:
            state, _ = run_model_at_eir(params, eir, years=30)
            outputs = extract_model_outputs(state, params)
            model_true = outputs["prevalence_by_age"]
            model_rdt = outputs["detected_prevalence_by_age"]
        except Exception as e:
            print(f"Error for scenario {scenario_name}: {e}")
            model_true = [0] * 4
            model_rdt = [0] * 4

        # Plot bars
        ax.bar(x - width, emod_true, width, label='emodlib True', color='blue', alpha=0.7)
        ax.bar(x, model_true, width, label='Model True', color='blue', alpha=0.3, hatch='//')
        ax.bar(x + width, emod_rdt, width, label='emodlib RDT+', color='green', alpha=0.7)
        # Use hatched bars for model RDT to avoid crowding

        ax.set_ylabel('Prevalence', fontsize=10)
        ax.set_title(f'EIR = {eir:.0f}', fontsize=11, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(age_labels, fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(True, alpha=0.3, axis='y')


def plot_immunity_by_age(
    targets: Dict[str, Any],
    params: Parameters,
    axes: List[plt.Axes]
) -> None:
    """Plot immunity distribution by age comparing emodlib and model."""
    age_labels = ['0-5', '5-15', '15-50', '50+']
    imm_labels = ['Low', 'Medium', 'High']
    colors = ['#ff6b6b', '#ffd93d', '#6bcb77']

    for idx, (scenario_name, data) in enumerate(targets.items()):
        if idx >= len(axes):
            break

        ax = axes[idx]
        eir = data["overall"]["annual_eir"]

        # Extract emodlib immunity distribution by age
        emod_imm = np.array(data["immunity_distribution"])  # [4 ages x 3 imm]

        # Run model and get immunity distribution
        try:
            state, _ = run_model_at_eir(params, eir, years=30)
            _, _, model_imm = compute_model_prevalence_by_age_immunity(state, params)
        except Exception as e:
            print(f"Error for scenario {scenario_name}: {e}")
            model_imm = np.zeros((4, 3))

        x = np.arange(len(age_labels))
        width = 0.35

        # Stacked bar for emodlib
        bottom_emod = np.zeros(4)
        bottom_model = np.zeros(4)

        for i, (imm_label, color) in enumerate(zip(imm_labels, colors)):
            # emodlib bars
            ax.bar(x - width/2, emod_imm[:, i], width, bottom=bottom_emod,
                   label=f'emodlib {imm_label}' if idx == 0 else '', color=color, alpha=0.8)
            bottom_emod += emod_imm[:, i]

            # Model bars
            ax.bar(x + width/2, model_imm[:, i], width, bottom=bottom_model,
                   label=f'Model {imm_label}' if idx == 0 else '', color=color,
                   alpha=0.4, hatch='//')
            bottom_model += model_imm[:, i]

        ax.set_ylabel('Fraction', fontsize=10)
        ax.set_title(f'Immunity Distribution (EIR={eir:.0f})', fontsize=11, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(age_labels, fontsize=9)
        ax.set_ylim(0, 1.05)
        if idx == 0:
            ax.legend(fontsize=7, loc='upper left', ncol=2)
        ax.grid(True, alpha=0.3, axis='y')


def plot_model_trajectory(
    params: Parameters,
    target_eir: float,
    ax: plt.Axes,
    years: int = 30
) -> None:
    """Plot model trajectory during equilibration."""
    state, outputs = run_model_at_eir(params, target_eir, years=years, return_trajectory=True)

    if outputs is None:
        ax.text(0.5, 0.5, 'No trajectory data', ha='center', va='center', transform=ax.transAxes)
        return

    time_years = outputs["time"] / 365

    ax.plot(time_years, outputs["prevalence"], 'b-', linewidth=2, label='True prevalence')
    ax.plot(time_years, outputs["detected_prevalence"], 'g--', linewidth=2, label='RDT+ prevalence')
    ax.plot(time_years, outputs["clinical_prevalence"], 'r:', linewidth=2, label='Clinical prevalence')

    ax.set_xlabel('Years', fontsize=11)
    ax.set_ylabel('Prevalence', fontsize=11)
    ax.set_title(f'Model Equilibration (target EIR={target_eir:.0f})', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='right')
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)

    # Add annotation for final values
    final_prev = outputs["prevalence"][-1]
    final_eir = outputs["eir"][-1] * 365
    ax.annotate(f'Final: {final_prev:.2f}\nEIR: {final_eir:.1f}',
                xy=(time_years[-1], final_prev), xytext=(time_years[-1]-5, final_prev+0.1),
                fontsize=9, ha='right',
                arrowprops=dict(arrowstyle='->', color='gray'))


def plot_residuals(
    targets: Dict[str, Any],
    params: Parameters,
    ax: plt.Axes
) -> None:
    """Plot residuals (emodlib - model) for key outputs."""
    residuals_prev = []
    residuals_rdt = []
    eirs = []

    for scenario_name, data in targets.items():
        eir = data["overall"]["annual_eir"]
        eirs.append(eir)

        target_prev = data["overall"]["prevalence"]
        target_rdt = data["overall"]["rdt_prevalence"]

        try:
            state, _ = run_model_at_eir(params, eir, years=30)
            outputs = extract_model_outputs(state, params)
            residuals_prev.append(target_prev - outputs["prevalence"])
            residuals_rdt.append(target_rdt - outputs["detected_prevalence"])
        except:
            residuals_prev.append(0)
            residuals_rdt.append(0)

    x = np.arange(len(eirs))
    width = 0.35

    ax.bar(x - width/2, residuals_prev, width, label='True prevalence', color='blue', alpha=0.7)
    ax.bar(x + width/2, residuals_rdt, width, label='RDT+ prevalence', color='green', alpha=0.7)

    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_xlabel('EIR Scenario', fontsize=11)
    ax.set_ylabel('Residual (emodlib - model)', fontsize=11)
    ax.set_title('Model Residuals by Scenario', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'EIR={e:.0f}' for e in eirs], fontsize=9)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')


def generate_validation_plots(
    targets_file: str,
    calib_file: str,
    output_file: str,
    compare_default: bool = True
) -> None:
    """
    Generate comprehensive validation plots.

    Args:
        targets_file: Path to emodlib targets JSON
        calib_file: Path to calibration results JSON
        output_file: Path to save output figure
        compare_default: If True, also show default (uncalibrated) model
    """
    # Load data
    targets = load_emodlib_targets(targets_file)
    calib_results = load_calibration_results(calib_file)

    # Create calibrated parameters
    params = create_calibrated_params(calib_results)

    # Count scenarios
    n_scenarios = len(targets)

    # Create figure with subplots
    fig = plt.figure(figsize=(16, 14))

    # Layout:
    # Row 1: EIR-Prevalence curve (spans 2 cols), Residuals
    # Row 2: Prevalence by age (3 scenarios)
    # Row 3: Immunity by age (3 scenarios)
    # Row 4: Model trajectories (3 scenarios)

    # Row 1
    ax_eir = fig.add_subplot(4, 3, (1, 2))
    ax_resid = fig.add_subplot(4, 3, 3)

    # Row 2
    ax_prev = [fig.add_subplot(4, 3, i) for i in range(4, 7)]

    # Row 3
    ax_imm = [fig.add_subplot(4, 3, i) for i in range(7, 10)]

    # Row 4
    ax_traj = [fig.add_subplot(4, 3, i) for i in range(10, 13)]

    print("Plotting EIR-Prevalence curve...")
    plot_eir_prevalence_curve(targets, params, ax_eir)

    print("Plotting residuals...")
    plot_residuals(targets, params, ax_resid)

    print("Plotting prevalence by age...")
    plot_prevalence_by_age(targets, params, ax_prev)

    print("Plotting immunity distribution by age...")
    plot_immunity_by_age(targets, params, ax_imm)

    print("Plotting model trajectories...")
    eirs = [data["overall"]["annual_eir"] for data in targets.values()]
    for idx, eir in enumerate(eirs[:3]):
        plot_model_trajectory(params, eir, ax_traj[idx])

    # Add overall title
    fig.suptitle('Compartmental Model Calibration Validation', fontsize=14, fontweight='bold', y=0.98)

    # Add calibration summary text
    calib_text = f"Calibrated parameters:\n"
    for name, value in calib_results.get("parameters", {}).items():
        calib_text += f"  {name}: {value:.4f}\n"
    calib_text += f"Objective: {calib_results.get('objective', 'N/A'):.4f}"

    fig.text(0.02, 0.02, calib_text, fontsize=8, family='monospace',
             verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout(rect=[0, 0.08, 1, 0.96])

    # Save
    print(f"Saving to {output_file}...")
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Validation plots saved to: {output_file}")


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description='Visualize calibration results')
    parser.add_argument('--targets', type=str,
                        default='calibration_targets/all_targets.json',
                        help='Path to emodlib targets file')
    parser.add_argument('--calib', type=str,
                        default='calibration_output/calibration_results.json',
                        help='Path to calibration results file')
    parser.add_argument('--output', type=str,
                        default='calibration_output/validation_plots.png',
                        help='Path for output figure')

    args = parser.parse_args()

    # Get absolute paths relative to this file
    base_dir = Path(__file__).parent
    targets_file = base_dir / args.targets
    calib_file = base_dir / args.calib
    output_file = base_dir / args.output

    # Ensure output directory exists
    output_file.parent.mkdir(parents=True, exist_ok=True)

    generate_validation_plots(
        str(targets_file),
        str(calib_file),
        str(output_file)
    )


if __name__ == "__main__":
    main()
