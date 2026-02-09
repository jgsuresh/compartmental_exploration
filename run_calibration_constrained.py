"""
Calibration with monotonicity constraints on MOI immunity multipliers.

Ensures moi_immunity_mult_0 <= moi_immunity_mult_1 <= moi_immunity_mult_2
(more concurrent infections = faster immunity building).
"""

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
)
import jax
import jax.numpy as jnp


def create_realistic_targets():
    """Create realistic calibration targets."""
    eirs = np.array([5, 10, 20, 50, 100, 200])
    target_prevalences = np.array([
        [0.08, 0.12, 0.06, 0.04],  # EIR=5
        [0.15, 0.22, 0.12, 0.08],  # EIR=10
        [0.25, 0.35, 0.20, 0.14],  # EIR=20
        [0.40, 0.55, 0.32, 0.22],  # EIR=50
        [0.50, 0.65, 0.40, 0.28],  # EIR=100
        [0.55, 0.70, 0.45, 0.32],  # EIR=200
    ])
    return eirs, target_prevalences


def objective_with_monotonicity_penalty(
    param_vector: jnp.ndarray,
    base_jax_params,
    param_specs,
    param_names,
    target_eirs: jnp.ndarray,
    target_prevalences: jnp.ndarray,
    years: int = 15,
    dt: float = 2.0,
    monotonicity_weight: float = 1.0,
):
    """
    Objective function with penalty for violating MOI monotonicity.

    Penalty is applied if moi_immunity_mult is not monotonically increasing.
    """
    jax_params = update_jax_params(base_jax_params, param_vector, param_specs)
    n_scenarios = target_eirs.shape[0]

    # Compute main loss
    def body_fn(i, total_loss):
        eir = target_eirs[i]
        target_prev = target_prevalences[i]
        final_state = run_single_scenario_euler(jax_params, eir, years, dt, 10000.0)
        model_prev = compute_detected_prevalence_by_age_vectorized(final_state, jax_params)
        return total_loss + jnp.mean((model_prev - target_prev) ** 2)

    mse_loss = jax.lax.fori_loop(0, n_scenarios, body_fn, 0.0) / n_scenarios

    # Monotonicity penalty for moi_immunity_mult
    # Find indices of moi_immunity_mult parameters
    moi_indices = []
    for i, name in enumerate(param_names):
        if name.startswith("moi_immunity_mult_"):
            moi_indices.append((int(name[-1]), i))

    monotonicity_penalty = 0.0
    if len(moi_indices) >= 2:
        moi_indices.sort()  # Sort by MOI level
        for j in range(len(moi_indices) - 1):
            idx_lower = moi_indices[j][1]
            idx_higher = moi_indices[j + 1][1]
            # Penalty if higher MOI level has LOWER multiplier
            violation = jnp.maximum(0.0, param_vector[idx_lower] - param_vector[idx_higher])
            monotonicity_penalty = monotonicity_penalty + violation ** 2

    total_loss = mse_loss + monotonicity_weight * monotonicity_penalty

    return total_loss, mse_loss, monotonicity_penalty


def calibrate_with_monotonicity(
    base_jax_params,
    target_eirs,
    target_prevalences,
    param_names,
    n_iterations=400,
    learning_rate=0.02,
    patience=60,
    monotonicity_weight=1.0,
    verbose=True,
):
    """Calibration with monotonicity constraints."""
    import optax

    param_specs = [DEFAULT_PARAM_SPECS[name] for name in param_names]
    lowers, uppers = get_param_bounds(param_specs)

    # Initialize
    x0_constrained = jnp.array([spec.default for spec in param_specs])
    x0 = to_unconstrained(x0_constrained, lowers, uppers)

    target_eirs_jax = jnp.array(target_eirs, dtype=jnp.float32)
    target_prev_jax = jnp.array(target_prevalences, dtype=jnp.float32)

    def objective_unconstrained(y):
        x = to_constrained(y, lowers, uppers)
        total_loss, mse, penalty = objective_with_monotonicity_penalty(
            x, base_jax_params, param_specs, param_names,
            target_eirs_jax, target_prev_jax,
            years=15, dt=2.0, monotonicity_weight=monotonicity_weight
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
        print(f"Starting calibration with monotonicity constraint (weight={monotonicity_weight})...")
        print(f"  Parameters: {len(param_names)}")
        print(f"  Learning rate: {learning_rate}")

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
            # Check monotonicity violation
            x = to_constrained(params, lowers, uppers)
            _, mse, penalty = objective_with_monotonicity_penalty(
                x, base_jax_params, param_specs, param_names,
                target_eirs_jax, target_prev_jax,
                monotonicity_weight=monotonicity_weight
            )
            print(f"  Iter {i+1}: loss={loss_val:.6f} (MSE={float(mse):.6f}, penalty={float(penalty):.6f})")

        if patience_counter >= patience:
            if verbose:
                print(f"  Early stopping at iteration {i+1}")
            break

    final_x = to_constrained(best_params, lowers, uppers)
    result = {name: float(final_x[i]) for i, name in enumerate(param_names)}

    if verbose:
        print(f"\nCalibration complete. Final loss: {best_loss:.6f}")
        print("Calibrated parameters:")
        for name, val in result.items():
            spec = DEFAULT_PARAM_SPECS[name]
            print(f"  {name}: {val:.6f} (default: {spec.default:.6f})")

    return result, best_loss, loss_history


def run_constrained_calibration():
    """Run calibration with and without monotonicity constraint."""
    print("=" * 70)
    print("CALIBRATION WITH MONOTONICITY CONSTRAINTS")
    print("=" * 70)
    print("\nEnsures: moi_immunity_mult_0 <= moi_immunity_mult_1 <= moi_immunity_mult_2")
    print("(More concurrent infections should build immunity faster)\n")

    params = Parameters()
    base_jax_params = params_to_jax(params, target_eir=50.0)
    eirs, target_prevs = create_realistic_targets()

    param_names = [
        "immunity_protection_M",
        "immunity_protection_H",
        "immunity_clearance_mult_M",
        "immunity_clearance_mult_H",
        "immunity_wane_rate",
        "immunity_build_rate",
        "moi_immunity_mult_0",
        "moi_immunity_mult_1",
        "moi_immunity_mult_2",
        "base_clearance_rate",
        "infectiousness_early_L",
        "infectiousness_late_L",
    ]

    # Run WITHOUT constraint (for comparison)
    print("-" * 70)
    print("WITHOUT monotonicity constraint:")
    print("-" * 70)
    result_unconstrained, loss_unconstrained, _ = calibrate_with_monotonicity(
        base_jax_params, eirs, target_prevs, param_names,
        n_iterations=400, monotonicity_weight=0.0, verbose=True
    )

    # Run WITH constraint
    print("\n" + "-" * 70)
    print("WITH monotonicity constraint (weight=1.0):")
    print("-" * 70)
    result_constrained, loss_constrained, _ = calibrate_with_monotonicity(
        base_jax_params, eirs, target_prevs, param_names,
        n_iterations=400, monotonicity_weight=1.0, verbose=True
    )

    # Compare
    print("\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)

    print(f"\n{'Parameter':<30} {'Unconstrained':>14} {'Constrained':>14}")
    print("-" * 60)
    for name in param_names:
        print(f"{name:<30} {result_unconstrained[name]:>14.4f} {result_constrained[name]:>14.4f}")

    print("-" * 60)
    print(f"{'Final Loss':<30} {loss_unconstrained:>14.6f} {loss_constrained:>14.6f}")

    # Check monotonicity
    print("\nMonotonicity check:")
    moi_unc = [result_unconstrained[f"moi_immunity_mult_{i}"] for i in range(3)]
    moi_con = [result_constrained[f"moi_immunity_mult_{i}"] for i in range(3)]

    print(f"  Unconstrained: {moi_unc[0]:.3f} -> {moi_unc[1]:.3f} -> {moi_unc[2]:.3f}")
    is_monotonic_unc = moi_unc[0] <= moi_unc[1] <= moi_unc[2]
    print(f"    Monotonic: {is_monotonic_unc}")

    print(f"  Constrained:   {moi_con[0]:.3f} -> {moi_con[1]:.3f} -> {moi_con[2]:.3f}")
    is_monotonic_con = moi_con[0] <= moi_con[1] <= moi_con[2]
    print(f"    Monotonic: {is_monotonic_con}")

    # Plot comparison
    plot_moi_comparison(result_unconstrained, result_constrained)

    return result_unconstrained, result_constrained


def plot_moi_comparison(result_unconstrained, result_constrained, save_path=None):
    """Plot MOI multipliers comparison."""
    fig, ax = plt.subplots(figsize=(8, 5))

    moi_levels = [1, 2, 3]  # 1, 2, 3+ infections
    moi_unc = [result_unconstrained[f"moi_immunity_mult_{i}"] for i in range(3)]
    moi_con = [result_constrained[f"moi_immunity_mult_{i}"] for i in range(3)]
    defaults = [1.0, 1.2, 1.4]

    x = np.array(moi_levels)
    width = 0.25

    ax.bar(x - width, defaults, width, label='Default', color='gray', alpha=0.5)
    ax.bar(x, moi_unc, width, label='Unconstrained', color='#e74c3c', alpha=0.8)
    ax.bar(x + width, moi_con, width, label='Constrained', color='#27ae60', alpha=0.8)

    ax.set_xlabel('Number of Concurrent Infections (MOI)', fontsize=11)
    ax.set_ylabel('Immunity Build Rate Multiplier', fontsize=11)
    ax.set_title('MOI Effect on Immunity Building\n(Higher = Faster Immunity Acquisition)', fontsize=12)
    ax.set_xticks(moi_levels)
    ax.set_xticklabels(['1', '2', '3+'])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Add annotation about expected pattern
    ax.annotate('Expected: monotonically increasing\n(more infections = faster immunity)',
                xy=(2.5, max(max(moi_unc), max(moi_con)) * 0.95),
                fontsize=9, ha='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    if save_path is None:
        save_path = Path(__file__).parent / "moi_multiplier_comparison.png"

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved plot to {save_path}")
    plt.show()

    return fig


if __name__ == "__main__":
    result_unc, result_con = run_constrained_calibration()
