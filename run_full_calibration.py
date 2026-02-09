"""
Calibrate compartmental model against EMOD targets with age-dependent biting.

Multi-target calibration:
- RDT prevalence by age (primary, weight 1.0)
- Mean immunity by age (secondary, weight 0.3)
- Immunity distribution by age (tertiary, weight 0.2)

Uses functional parameter names from DEFAULT_PARAM_SPECS.
"""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

from .parameters import Parameters
from .model_jax import params_to_jax
from .calibration_autodiff import (
    DEFAULT_PARAM_SPECS,
    update_jax_params,
    run_single_scenario_euler,
    to_constrained,
    to_unconstrained,
    get_param_bounds,
)
from .dynamics_jax_vectorized import (
    compute_detected_prevalence_by_age_vectorized,
    compute_mean_immunity_by_age_vectorized,
    compute_immunity_distribution_by_age_vectorized,
)
import jax
import jax.numpy as jnp


def load_emod_targets():
    """Load EMOD targets from emod_targets_age_biting.json.

    Returns:
        eirs: (6,) array of annual EIRs
        rdt_prevalence: (6, 4) array of RDT prevalence by age
        mean_immunity: (6, 4) array of mean immunity by age
        immunity_dist: (6, 4, 5) array of immunity distribution
    """
    targets_path = Path(__file__).parent / "emod_targets_age_biting.json"
    with open(targets_path) as f:
        data = json.load(f)

    eirs = []
    rdt_prevalence = []
    mean_immunity = []
    immunity_dist = []

    for key in ["eir_5", "eir_10", "eir_20", "eir_50", "eir_100", "eir_200"]:
        entry = data[key]
        eirs.append(entry["annual_eir"])
        rdt_prevalence.append(entry["rdt_prevalence_by_age"])
        mean_immunity.append(entry["mean_immunity_by_age"])
        immunity_dist.append(entry["immunity_distribution"])

    return (
        np.array(eirs),
        np.array(rdt_prevalence),
        np.array(mean_immunity),
        np.array(immunity_dist),
    )


def compute_monotonicity_penalty(param_vector, param_names, weight=1.0):
    """Compute penalty for violating monotonicity constraints.

    Constraints (using functional parameter names):
    - detection_*_low >= detection_*_high (higher immunity = lower detection)
    - immunity_clearance_high >= immunity_clearance_low
    - moi_immunity_mult_2 >= moi_immunity_mult_1 >= 1.0
    """
    penalty = 0.0

    def get_idx(name):
        if name in param_names:
            return param_names.index(name)
        return None

    # detection_early_low >= detection_early_high
    i_lo = get_idx("detection_early_low")
    i_hi = get_idx("detection_early_high")
    if i_lo is not None and i_hi is not None:
        violation = jnp.maximum(0.0, param_vector[i_hi] - param_vector[i_lo])
        penalty = penalty + violation ** 2

    # detection_late_low >= detection_late_high
    i_lo = get_idx("detection_late_low")
    i_hi = get_idx("detection_late_high")
    if i_lo is not None and i_hi is not None:
        violation = jnp.maximum(0.0, param_vector[i_hi] - param_vector[i_lo])
        penalty = penalty + violation ** 2

    # immunity_clearance_high >= immunity_clearance_low
    i_lo = get_idx("immunity_clearance_low")
    i_hi = get_idx("immunity_clearance_high")
    if i_lo is not None and i_hi is not None:
        violation = jnp.maximum(0.0, param_vector[i_lo] - param_vector[i_hi])
        penalty = penalty + violation ** 2

    # moi_immunity_mult_1 >= 1.0
    i_m1 = get_idx("moi_immunity_mult_1")
    if i_m1 is not None:
        violation = jnp.maximum(0.0, 1.0 - param_vector[i_m1])
        penalty = penalty + violation ** 2

    # moi_immunity_mult_2 >= moi_immunity_mult_1
    i_m2 = get_idx("moi_immunity_mult_2")
    if i_m1 is not None and i_m2 is not None:
        violation = jnp.maximum(0.0, param_vector[i_m1] - param_vector[i_m2])
        penalty = penalty + violation ** 2

    return weight * penalty


def objective_with_constraints(
    param_vector,
    base_jax_params,
    param_specs,
    param_names,
    target_eirs,
    target_rdt_prev,
    target_mean_imm,
    target_imm_dist,
    years=50,
    dt=2.0,
    monotonicity_weight=1.0,
    w_rdt=1.0,
    w_imm_mean=0.3,
    w_imm_dist=0.2,
):
    """Multi-target objective with monotonicity constraints."""
    jax_params = update_jax_params(base_jax_params, param_vector, param_specs)
    n_scenarios = target_eirs.shape[0]
    n_immunity = jax_params.n_immunity

    def body_fn(i, losses):
        rdt_loss, imm_mean_loss, imm_dist_loss = losses
        eir = target_eirs[i]
        final_state = run_single_scenario_euler(jax_params, eir, years, dt, 10000.0)

        # RDT prevalence
        model_rdt = compute_detected_prevalence_by_age_vectorized(final_state, jax_params)
        rdt_loss = rdt_loss + jnp.mean((model_rdt - target_rdt_prev[i]) ** 2)

        # Mean immunity
        model_imm = compute_mean_immunity_by_age_vectorized(final_state, n_immunity)
        imm_mean_loss = imm_mean_loss + jnp.mean((model_imm - target_mean_imm[i]) ** 2)

        # Immunity distribution (4 ages x 5 levels)
        model_dist = compute_immunity_distribution_by_age_vectorized(final_state, n_immunity)
        imm_dist_loss = imm_dist_loss + jnp.mean((model_dist - target_imm_dist[i]) ** 2)

        return (rdt_loss, imm_mean_loss, imm_dist_loss)

    init_losses = (0.0, 0.0, 0.0)
    rdt_loss, imm_mean_loss, imm_dist_loss = jax.lax.fori_loop(
        0, n_scenarios, body_fn, init_losses
    )
    rdt_loss = rdt_loss / n_scenarios
    imm_mean_loss = imm_mean_loss / n_scenarios
    imm_dist_loss = imm_dist_loss / n_scenarios

    mse_loss = w_rdt * rdt_loss + w_imm_mean * imm_mean_loss + w_imm_dist * imm_dist_loss
    penalty = compute_monotonicity_penalty(param_vector, param_names, monotonicity_weight)

    return mse_loss + penalty, rdt_loss, imm_mean_loss, imm_dist_loss, penalty


def calibrate_full(
    base_jax_params,
    target_eirs,
    target_rdt_prev,
    target_mean_imm,
    target_imm_dist,
    param_names,
    n_iterations=800,
    learning_rate=0.02,
    patience=120,
    monotonicity_weight=1.0,
    years=50,
    dt=2.0,
    verbose=True,
):
    """Full calibration with multi-target loss and constraints."""
    import optax

    param_specs = [DEFAULT_PARAM_SPECS[name] for name in param_names]
    lowers, uppers = get_param_bounds(param_specs)

    x0_constrained = jnp.array([spec.default for spec in param_specs])
    x0 = to_unconstrained(x0_constrained, lowers, uppers)

    target_eirs_jax = jnp.array(target_eirs, dtype=jnp.float32)
    target_rdt_jax = jnp.array(target_rdt_prev, dtype=jnp.float32)
    target_imm_jax = jnp.array(target_mean_imm, dtype=jnp.float32)
    target_dist_jax = jnp.array(target_imm_dist, dtype=jnp.float32)

    def objective_unconstrained(y):
        x = to_constrained(y, lowers, uppers)
        total_loss, _, _, _, _ = objective_with_constraints(
            x, base_jax_params, param_specs, param_names,
            target_eirs_jax, target_rdt_jax, target_imm_jax, target_dist_jax,
            years=years, dt=dt, monotonicity_weight=monotonicity_weight,
        )
        return total_loss

    loss_and_grad = jax.value_and_grad(objective_unconstrained)

    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(x0)

    @jax.jit
    def step(params, opt_state):
        loss, grads = loss_and_grad(params)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_opt_state, loss

    params = x0
    best_loss = float('inf')
    best_params = params
    patience_counter = 0
    loss_history = []

    if verbose:
        print(f"Starting calibration with {len(param_names)} parameters...")
        print(f"  Learning rate: {learning_rate}, years: {years}, patience: {patience}")

    for i in range(n_iterations):
        params, opt_state, loss = step(params, opt_state)
        loss_val = float(loss)
        loss_history.append(loss_val)

        if loss_val < best_loss - 1e-6:
            best_loss = loss_val
            best_params = params
            patience_counter = 0
        else:
            patience_counter += 1

        if verbose and (i + 1) % 50 == 0:
            x = to_constrained(params, lowers, uppers)
            _, rdt_l, imm_l, dist_l, pen_l = objective_with_constraints(
                x, base_jax_params, param_specs, param_names,
                target_eirs_jax, target_rdt_jax, target_imm_jax, target_dist_jax,
                years=years, dt=dt, monotonicity_weight=monotonicity_weight,
            )
            print(f"  Iter {i+1}: loss={loss_val:.6f} "
                  f"(RDT={float(rdt_l):.6f}, ImmMean={float(imm_l):.6f}, "
                  f"ImmDist={float(dist_l):.6f}, penalty={float(pen_l):.6f})")

        if patience_counter >= patience:
            if verbose:
                print(f"  Early stopping at iteration {i+1}")
            break

    final_x = to_constrained(best_params, lowers, uppers)
    result = {name: float(final_x[i]) for i, name in enumerate(param_names)}

    return result, best_loss, loss_history


def print_results(result, param_names):
    """Print calibration results organized by category."""
    print("\n" + "=" * 70)
    print("CALIBRATED PARAMETERS")
    print("=" * 70)

    categories = {
        "Immunity Protection": [
            "immunity_protection_max", "immunity_protection_rate",
        ],
        "Immunity Clearance": [
            "immunity_clearance_low", "immunity_clearance_high",
        ],
        "Immunity Dynamics": [
            "immunity_wane_rate", "immunity_build_rate", "immunity_build_saturation",
        ],
        "MOI Immunity Effect": [
            "moi_immunity_mult_1", "moi_immunity_mult_2",
        ],
        "MOI Multipliers": [
            "moi_mult_0", "moi_mult_1", "moi_mult_2",
        ],
        "Detection (Early/Late)": [
            "detection_early_low", "detection_early_high",
            "detection_late_low", "detection_late_high",
        ],
        "Clinical Probability": [
            "clinical_prob_early_low", "clinical_prob_early_high",
            "clinical_prob_late_low", "clinical_prob_late_high",
        ],
        "Other": [
            "base_clearance_rate", "vector_to_human_prob",
        ],
    }

    for category, params in categories.items():
        category_params = [p for p in params if p in param_names]
        if category_params:
            print(f"\n{category}:")
            for name in category_params:
                spec = DEFAULT_PARAM_SPECS[name]
                val = result[name]
                print(f"  {name:<30} {val:>10.4f}  (default: {spec.default:.4f})")


def plot_results(result, param_names, base_jax_params, emod_targets, save_dir=None):
    """Plot model vs EMOD comparison."""
    if save_dir is None:
        save_dir = Path(__file__).parent

    eirs, target_rdt, target_imm, target_dist = emod_targets

    param_specs = [DEFAULT_PARAM_SPECS[name] for name in param_names]
    param_vector = jnp.array([result[name] for name in param_names])
    calibrated_params = update_jax_params(base_jax_params, param_vector, param_specs)
    n_immunity = calibrated_params.n_immunity

    # Run model for each EIR
    model_rdt = []
    model_imm = []
    model_dist = []
    for eir in eirs:
        final_state = run_single_scenario_euler(
            calibrated_params, eir, years=50, dt=2.0, population=10000.0
        )
        model_rdt.append(np.array(
            compute_detected_prevalence_by_age_vectorized(final_state, calibrated_params)
        ))
        model_imm.append(np.array(
            compute_mean_immunity_by_age_vectorized(final_state, n_immunity)
        ))
        model_dist.append(np.array(
            compute_immunity_distribution_by_age_vectorized(final_state, n_immunity)
        ))
    model_rdt = np.array(model_rdt)
    model_imm = np.array(model_imm)
    model_dist = np.array(model_dist)

    age_midpoints = [2.5, 10, 32.5, 75]
    eir_colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(eirs)))

    # Plot 1: RDT prevalence by age
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    for idx, (eir, color) in enumerate(zip(eirs, eir_colors)):
        ax.plot(age_midpoints, target_rdt[idx], 'o--', color=color, alpha=0.5, markersize=8)
        ax.plot(age_midpoints, model_rdt[idx], 's-', color=color,
                label=f'EIR={eir}', linewidth=2, markersize=6)
    ax.set_xlabel('Age (years)')
    ax.set_ylabel('RDT Prevalence')
    ax.set_title('RDT Prevalence by Age\n(Dashed=EMOD, Solid=Model)')
    ax.legend(title='Annual EIR', fontsize=8)
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)

    # Plot 2: Mean immunity by age
    ax = axes[1]
    for idx, (eir, color) in enumerate(zip(eirs, eir_colors)):
        ax.plot(age_midpoints, target_imm[idx], 'o--', color=color, alpha=0.5, markersize=8)
        ax.plot(age_midpoints, model_imm[idx], 's-', color=color,
                label=f'EIR={eir}', linewidth=2, markersize=6)
    ax.set_xlabel('Age (years)')
    ax.set_ylabel('Mean Immunity (fraction)')
    ax.set_title('Mean Immunity by Age\n(Dashed=EMOD, Solid=Model)')
    ax.legend(title='Annual EIR', fontsize=8)
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / "calibration_results.png", dpi=150, bbox_inches='tight')
    print(f"\nSaved: {save_dir / 'calibration_results.png'}")
    plt.close()

    # Plot 3: Immunity distribution heatmaps for select EIRs
    sel_eirs = [0, 2, 5]  # indices for EIR=5, 20, 200
    fig, axes = plt.subplots(2, len(sel_eirs), figsize=(5 * len(sel_eirs), 8))
    age_labels = ['0-5', '5-15', '15-50', '50+']
    imm_labels = [f'L{i}' for i in range(n_immunity)]

    for col, ei in enumerate(sel_eirs):
        # EMOD
        ax = axes[0, col]
        im = ax.imshow(target_dist[ei], aspect='auto', vmin=0, vmax=0.7, cmap='YlOrRd')
        ax.set_title(f'EMOD EIR={int(eirs[ei])}')
        ax.set_yticks(range(4))
        ax.set_yticklabels(age_labels)
        ax.set_xticks(range(n_immunity))
        ax.set_xticklabels(imm_labels)
        if col == 0:
            ax.set_ylabel('Age group')
        plt.colorbar(im, ax=ax)

        # Model
        ax = axes[1, col]
        im = ax.imshow(model_dist[ei], aspect='auto', vmin=0, vmax=0.7, cmap='YlOrRd')
        ax.set_title(f'Model EIR={int(eirs[ei])}')
        ax.set_yticks(range(4))
        ax.set_yticklabels(age_labels)
        ax.set_xticks(range(n_immunity))
        ax.set_xticklabels(imm_labels)
        if col == 0:
            ax.set_ylabel('Age group')
        ax.set_xlabel('Immunity level')
        plt.colorbar(im, ax=ax)

    plt.suptitle('Immunity Distribution: EMOD vs Model', fontsize=13)
    plt.tight_layout()
    plt.savefig(save_dir / "calibration_immunity_dist.png", dpi=150, bbox_inches='tight')
    print(f"Saved: {save_dir / 'calibration_immunity_dist.png'}")
    plt.close()

    # Fit metrics
    rdt_mse = np.mean((model_rdt - target_rdt) ** 2)
    imm_mse = np.mean((model_imm - target_imm) ** 2)
    print(f"\nFit Metrics:")
    print(f"  RDT prevalence MSE: {rdt_mse:.6f}")
    print(f"  Mean immunity MSE:  {imm_mse:.6f}")
    print(f"  RDT prevalence MAE: {np.mean(np.abs(model_rdt - target_rdt)):.4f}")


def main():
    """Run calibration against EMOD targets."""
    print("=" * 70)
    print("CALIBRATION AGAINST EMOD TARGETS (AGE-DEPENDENT BITING)")
    print("=" * 70)

    params = Parameters()
    base_jax_params = params_to_jax(params, target_eir=50.0)

    eirs, target_rdt, target_imm, target_dist = load_emod_targets()

    print(f"\nEMOD targets loaded: {len(eirs)} EIR scenarios")
    print(f"  EIRs: {eirs}")
    print(f"  RDT prevalence range: {target_rdt.min():.2f} - {target_rdt.max():.2f}")
    print(f"  Mean immunity range:  {target_imm.min():.2f} - {target_imm.max():.2f}")

    # Parameters to calibrate (~22)
    param_names = [
        # Immunity (7)
        "immunity_protection_max",
        "immunity_protection_rate",
        "immunity_clearance_low",
        "immunity_clearance_high",
        "immunity_wane_rate",
        "immunity_build_rate",
        "immunity_build_saturation",
        # Detection (4)
        "detection_early_low",
        "detection_early_high",
        "detection_late_low",
        "detection_late_high",
        # Clinical (4)
        "clinical_prob_early_low",
        "clinical_prob_early_high",
        "clinical_prob_late_low",
        "clinical_prob_late_high",
        # MOI (5)
        "moi_immunity_mult_1",
        "moi_immunity_mult_2",
        "moi_mult_0",
        "moi_mult_1",
        "moi_mult_2",
        # Clearance (1)
        "base_clearance_rate",
        # Transmission (1)
        "vector_to_human_prob",
    ]

    print(f"\nCalibrating {len(param_names)} parameters:")
    for name in param_names:
        spec = DEFAULT_PARAM_SPECS[name]
        print(f"  {name:<30} [{spec.lower:.4f}, {spec.upper:.4f}] default={spec.default:.4f}")

    result, loss, history = calibrate_full(
        base_jax_params, eirs, target_rdt, target_imm, target_dist,
        param_names,
        n_iterations=800,
        learning_rate=0.02,
        patience=120,
        monotonicity_weight=1.0,
        years=50,
        dt=2.0,
        verbose=True,
    )

    print_results(result, param_names)
    print(f"\nFinal Loss: {loss:.6f}")

    emod_targets = (eirs, target_rdt, target_imm, target_dist)
    plot_results(result, param_names, base_jax_params, emod_targets)

    # Monotonicity checks
    print("\n" + "-" * 70)
    print("Monotonicity Checks:")
    moi = [1.0, result["moi_immunity_mult_1"], result["moi_immunity_mult_2"]]
    print(f"  MOI immunity mult: {moi[0]:.3f} (fixed) <= {moi[1]:.3f} <= {moi[2]:.3f} : "
          f"{moi[0] <= moi[1] <= moi[2]}")
    print(f"  detection_early:   low={result['detection_early_low']:.3f} >= "
          f"high={result['detection_early_high']:.3f} : "
          f"{result['detection_early_low'] >= result['detection_early_high']}")
    print(f"  detection_late:    low={result['detection_late_low']:.3f} >= "
          f"high={result['detection_late_high']:.3f} : "
          f"{result['detection_late_low'] >= result['detection_late_high']}")
    print(f"  imm_clearance:     low={result['immunity_clearance_low']:.3f} <= "
          f"high={result['immunity_clearance_high']:.3f} : "
          f"{result['immunity_clearance_low'] <= result['immunity_clearance_high']}")

    return result


if __name__ == "__main__":
    result = main()
