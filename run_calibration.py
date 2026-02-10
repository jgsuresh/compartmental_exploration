"""
Calibrate compartmental model against emodlib targets.

Usage:
    python -m compartmental_exploration.run_calibration [--baseline-only] [--iters N]

Targets file: emod_targets_age_biting.json
"""

import json
import time
import numpy as np
import jax
import jax.numpy as jnp
from pathlib import Path
from typing import Dict, List, Tuple, Any

from .parameters import Parameters
from .model_jax import params_to_jax
from .core_jax import N_AGES, DEFAULT_N_IMMUNITY
from .dynamics_jax_vectorized import (
    compute_prevalence_by_age_vectorized,
    compute_detected_prevalence_by_age_vectorized,
    compute_immunity_distribution_by_age_vectorized,
    compute_mean_immunity_by_age_vectorized,
)
from .calibration_autodiff import (
    DEFAULT_PARAM_SPECS,
    ParamSpec,
    euler_integrate,
    update_jax_params,
    create_param_vector,
    get_param_bounds,
    to_unconstrained,
    to_constrained,
    _generate_immunity_arrays_jax,
    compute_derivatives_vectorized,
    IMMUNITY_PARAMS,
    IMMUNITY_BUILD_PARAMS,
    DETECTION_PARAMS,
    FUNCTIONAL_PARAMS,
)
from .core_jax import initialize_state_jax


# ============================================================================
# LOAD TARGETS
# ============================================================================

def load_targets(filepath: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load emod_targets_age_biting.json and return (scenarios, metadata)."""
    with open(filepath, 'r') as f:
        data = json.load(f)

    metadata = data.pop("_metadata", {})
    scenarios = {}
    for key, val in data.items():
        scenarios[key] = val

    return scenarios, metadata


def targets_to_arrays(scenarios: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Convert target scenarios to numpy arrays for calibration.

    Returns dict with:
        eirs: (n_scenarios,)
        true_prev: (n_scenarios, 4)
        rdt_prev: (n_scenarios, 4)
        mean_immunity: (n_scenarios, 4)
        immunity_dist: (n_scenarios, 4, 5)
        infectiousness: (n_scenarios, 4, 5)
        std_err_rdt: (n_scenarios, 4)
        std_err_imm: (n_scenarios, 4)
    """
    sorted_items = sorted(scenarios.items(), key=lambda x: x[1]["annual_eir"])

    eirs, true_prev, rdt_prev, mean_imm = [], [], [], []
    imm_dist, infect, std_rdt, std_imm = [], [], [], []

    for key, sc in sorted_items:
        eirs.append(sc["annual_eir"])
        true_prev.append(sc["true_prevalence_by_age"])
        rdt_prev.append(sc["rdt_prevalence_by_age"])
        mean_imm.append(sc["mean_immunity_by_age"])
        imm_dist.append(sc["immunity_distribution"])
        infect.append(sc["mean_infectiousness_by_age_imm"])
        std_rdt.append(sc.get("std_err_rdt_prevalence_by_age", [0.01]*4))
        std_imm.append(sc.get("std_err_mean_immunity_by_age", [0.01]*4))

    return {
        "eirs": np.array(eirs),
        "true_prev": np.array(true_prev),
        "rdt_prev": np.array(rdt_prev),
        "mean_immunity": np.array(mean_imm),
        "immunity_dist": np.array(imm_dist),
        "infectiousness": np.array(infect),
        "std_err_rdt": np.array(std_rdt),
        "std_err_imm": np.array(std_imm),
    }


# ============================================================================
# RUN MODEL AT EQUILIBRIUM
# ============================================================================

def run_model_at_eir(params: Parameters, target_eir: float, years: int = 10, dt: float = 2.0) -> Dict[str, Any]:
    """Run model to equilibrium using input_eir mode and extract outputs.

    Uses Euler integration with input_eir (same as calibration objective)
    to ensure baseline comparison and calibration use identical model behavior.
    """
    n_immunity = params.n_immunity
    jax_params = params_to_jax(params, target_eir=50.0)  # K_L irrelevant in input_eir mode
    scaled_params = jax_params._replace(input_eir=target_eir)

    y0 = initialize_state_jax(
        population=10000.0,
        age_distribution=jnp.array([0.15, 0.25, 0.45, 0.15]),
        initial_prevalence=0.2,
        n_immunity=n_immunity,
    )
    state = euler_integrate(y0, scaled_params, years * 365.0, dt)

    true_prev = np.array(compute_prevalence_by_age_vectorized(state, n_immunity))
    rdt_prev = np.array(compute_detected_prevalence_by_age_vectorized(state, jax_params))
    mean_imm = np.array(compute_mean_immunity_by_age_vectorized(state, n_immunity))
    imm_dist = np.array(compute_immunity_distribution_by_age_vectorized(state, n_immunity))

    return {
        "true_prevalence_by_age": true_prev,
        "rdt_prevalence_by_age": rdt_prev,
        "mean_immunity_by_age": mean_imm,
        "immunity_distribution": imm_dist,
    }


# ============================================================================
# BASELINE COMPARISON
# ============================================================================

def run_baseline_comparison(targets: Dict[str, np.ndarray], params: Parameters) -> Dict[str, float]:
    """Run model at given params and compare to targets."""
    eirs = targets["eirs"]

    print(f"\n{'='*70}")
    print(f"MODEL vs TARGETS COMPARISON")
    print(f"{'='*70}")

    all_true_err = []
    all_rdt_err = []
    all_imm_err = []
    all_dist_err = []

    age_labels = ["<5", "5-15", "15-50", "50+"]

    for i, eir in enumerate(eirs):
        outputs = run_model_at_eir(params, float(eir))

        true_err = np.abs(outputs["true_prevalence_by_age"] - targets["true_prev"][i])
        rdt_err = np.abs(outputs["rdt_prevalence_by_age"] - targets["rdt_prev"][i])
        imm_err = np.abs(outputs["mean_immunity_by_age"] - targets["mean_immunity"][i])
        dist_err = np.abs(outputs["immunity_distribution"] - targets["immunity_dist"][i])

        all_true_err.append(true_err)
        all_rdt_err.append(rdt_err)
        all_imm_err.append(imm_err)
        all_dist_err.append(dist_err)

        print(f"\n--- EIR = {eir} ---")
        print(f"  True prevalence:     Model vs Target")
        for a in range(4):
            m = outputs["true_prevalence_by_age"][a]
            t = targets["true_prev"][i][a]
            print(f"    {age_labels[a]:>6s}: {m:.3f} vs {t:.3f}  (err={true_err[a]:.3f})")

        print(f"  RDT prevalence:")
        for a in range(4):
            m = outputs["rdt_prevalence_by_age"][a]
            t = targets["rdt_prev"][i][a]
            print(f"    {age_labels[a]:>6s}: {m:.3f} vs {t:.3f}  (err={rdt_err[a]:.3f})")

        print(f"  Mean immunity:")
        for a in range(4):
            m = outputs["mean_immunity_by_age"][a]
            t = targets["mean_immunity"][i][a]
            print(f"    {age_labels[a]:>6s}: {m:.3f} vs {t:.3f}  (err={imm_err[a]:.3f})")

    metrics = {
        "true_prev_mae": float(np.mean([e.mean() for e in all_true_err])),
        "rdt_prev_mae": float(np.mean([e.mean() for e in all_rdt_err])),
        "mean_imm_mae": float(np.mean([e.mean() for e in all_imm_err])),
        "imm_dist_mae": float(np.mean([e.mean() for e in all_dist_err])),
    }

    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"  True prevalence MAE:    {metrics['true_prev_mae']:.4f}")
    print(f"  RDT prevalence MAE:     {metrics['rdt_prev_mae']:.4f}")
    print(f"  Mean immunity MAE:      {metrics['mean_imm_mae']:.4f}")
    print(f"  Immunity dist MAE:      {metrics['imm_dist_mae']:.4f}")
    print(f"{'='*70}")

    return metrics


# ============================================================================
# MULTI-TARGET OBJECTIVE FUNCTION
# ============================================================================

def objective_multi_target(
    param_vector: jnp.ndarray,
    base_jax_params,
    param_specs: list,
    target_eirs: jnp.ndarray,
    target_true_prev: jnp.ndarray,
    target_rdt_prev: jnp.ndarray,
    target_mean_imm: jnp.ndarray,
    target_imm_dist: jnp.ndarray,
    weights: tuple,
    years: int = 10,
    dt: float = 2.0,
) -> float:
    """Multi-target objective: true prev + RDT prev + immunity distribution + mean immunity.

    weights is a tuple: (w_true, w_rdt, w_imm, w_dist) for JIT compatibility.
    """
    jax_params = update_jax_params(base_jax_params, param_vector, param_specs)
    n_scenarios = target_eirs.shape[0]
    n_immunity = jax_params.n_immunity

    w_true, w_rdt, w_imm, w_dist = weights

    def body_fn(i, losses):
        loss_true, loss_rdt, loss_imm, loss_dist = losses
        eir = target_eirs[i]

        # Run to equilibrium with input EIR
        scaled_params = jax_params._replace(input_eir=eir)
        y0 = initialize_state_jax(
            population=10000.0,
            age_distribution=jnp.array([0.15, 0.25, 0.45, 0.15]),
            initial_prevalence=0.2,
            n_immunity=n_immunity,
        )
        final_state = euler_integrate(y0, scaled_params, years * 365.0, dt)

        # True prevalence by age
        model_true = compute_prevalence_by_age_vectorized(final_state, n_immunity)
        loss_true = loss_true + jnp.mean((model_true - target_true_prev[i]) ** 2)

        # RDT prevalence by age
        model_rdt = compute_detected_prevalence_by_age_vectorized(final_state, jax_params)
        loss_rdt = loss_rdt + jnp.mean((model_rdt - target_rdt_prev[i]) ** 2)

        # Mean immunity by age
        model_imm = compute_mean_immunity_by_age_vectorized(final_state, n_immunity)
        loss_imm = loss_imm + jnp.mean((model_imm - target_mean_imm[i]) ** 2)

        # Immunity distribution by age (4 x n_immunity)
        model_dist = compute_immunity_distribution_by_age_vectorized(final_state, n_immunity)
        loss_dist = loss_dist + jnp.mean((model_dist - target_imm_dist[i]) ** 2)

        return (loss_true, loss_rdt, loss_imm, loss_dist)

    init_losses = (0.0, 0.0, 0.0, 0.0)
    loss_true, loss_rdt, loss_imm, loss_dist = jax.lax.fori_loop(
        0, n_scenarios, body_fn, init_losses
    )

    # Normalize and weight
    total = (
        w_true * loss_true / n_scenarios +
        w_rdt * loss_rdt / n_scenarios +
        w_imm * loss_imm / n_scenarios +
        w_dist * loss_dist / n_scenarios
    )
    total_weight = w_true + w_rdt + w_imm + w_dist
    return total / total_weight


# ============================================================================
# CALIBRATION
# ============================================================================

def run_calibration(
    targets: Dict[str, np.ndarray],
    params: Parameters,
    param_names: List[str] = None,
    weights: Dict[str, float] = None,
    n_iterations: int = 500,
    years: int = 10,
    dt: float = 2.0,
    verbose: bool = True,
) -> Tuple[Dict[str, float], List[float]]:
    """Run multi-target autodiff calibration using scipy L-BFGS-B.

    Returns:
        (best_params_dict, loss_history)
    """
    from scipy.optimize import minimize as scipy_minimize

    if param_names is None:
        param_names = [
            # Immunity protection & dynamics (7)
            "immunity_protection_max", "immunity_protection_rate",
            "immunity_clearance_low", "immunity_clearance_high",
            "immunity_wane_rate", "immunity_build_rate", "immunity_build_saturation",
            # Immunity building by MOI (2)
            "moi_immunity_mult_1", "moi_immunity_mult_2",
            # Base clearance (1)
            "base_clearance_rate",
            # Detection (4)
            "detection_early_low", "detection_early_high",
            "detection_late_low", "detection_late_high",
            # Early/late transition (1)
            "early_to_late_rate",
            # Transmission (1)
            "vector_to_human_prob",
        ]

    if weights is None:
        weights = {
            "true_prev": 1.0,
            "rdt_prev": 2.0,
            "mean_immunity": 1.5,
            "immunity_dist": 0.5,
        }

    # Convert weights dict to tuple for JIT
    weights_tuple = (
        weights["true_prev"],
        weights["rdt_prev"],
        weights["mean_immunity"],
        weights["immunity_dist"],
    )

    param_specs = [DEFAULT_PARAM_SPECS[name] for name in param_names]
    lowers, uppers = get_param_bounds(param_specs)

    # Initialize
    x0_constrained = create_param_vector(param_specs, use_defaults=True)
    x0 = to_unconstrained(x0_constrained, lowers, uppers)

    # Convert targets to JAX
    eirs_jax = jnp.array(targets["eirs"], dtype=jnp.float32)
    true_prev_jax = jnp.array(targets["true_prev"], dtype=jnp.float32)
    rdt_prev_jax = jnp.array(targets["rdt_prev"], dtype=jnp.float32)
    mean_imm_jax = jnp.array(targets["mean_immunity"], dtype=jnp.float32)
    imm_dist_jax = jnp.array(targets["immunity_dist"], dtype=jnp.float32)

    # Create base JAXParams
    base_jax_params = params_to_jax(params, target_eir=50.0)

    if verbose:
        print(f"\nCalibrating {len(param_names)} parameters:")
        for name in param_names:
            spec = DEFAULT_PARAM_SPECS[name]
            print(f"  {name}: [{spec.lower:.6f}, {spec.upper:.6f}] (default={spec.default:.6f})")
        print(f"\nWeights: {weights}")
        print(f"EIR levels: {list(targets['eirs'])}")
        print(f"Integrator: Euler (years={years}, dt={dt})")
        print(f"Optimizer: L-BFGS-B (maxiter={n_iterations})")

    # Objective in unconstrained space
    def objective_unconstrained(y):
        x = to_constrained(y, lowers, uppers)
        return objective_multi_target(
            x, base_jax_params, param_specs,
            eirs_jax, true_prev_jax, rdt_prev_jax,
            mean_imm_jax, imm_dist_jax, weights_tuple, years, dt,
        )

    # Single JIT-compiled value_and_grad (one forward + backward pass)
    @jax.jit
    def value_and_grad_fn(y):
        return jax.value_and_grad(objective_unconstrained)(y)

    # Cache last loss from objective eval for logging without extra forward pass
    loss_history = []
    _last_loss = [None]

    def scipy_fun_and_grad(y_np):
        y = jnp.array(y_np)
        loss, grad = value_and_grad_fn(y)
        loss_val = float(loss)
        _last_loss[0] = loss_val
        return loss_val, np.array(grad)

    def callback(xk):
        if _last_loss[0] is not None:
            loss_history.append(_last_loss[0])
            if verbose and len(loss_history) % 10 == 0:
                print(f"  Iter {len(loss_history):4d}: loss={_last_loss[0]:.6f}")

    if verbose:
        print(f"\nStarting L-BFGS-B optimization...")

    t_start = time.perf_counter()

    result = scipy_minimize(
        scipy_fun_and_grad,
        np.array(x0),
        method='L-BFGS-B',
        jac=True,
        options={'maxiter': n_iterations, 'disp': verbose},
        callback=callback,
    )

    elapsed = time.perf_counter() - t_start

    # Convert best params back to constrained space
    best_y = jnp.array(result.x)
    best_x = to_constrained(best_y, lowers, uppers)
    best_loss = float(result.fun)
    calibrated = dict(zip(param_names, [float(v) for v in best_x]))

    if verbose:
        print(f"\nCalibration complete in {elapsed:.1f}s ({result.nit} L-BFGS-B iterations)")
        print(f"Best loss: {best_loss:.6f}")
        print(f"Converged: {result.success} ({result.message})")
        print(f"\nCalibrated parameters:")
        for name, val in calibrated.items():
            spec = DEFAULT_PARAM_SPECS[name]
            print(f"  {name}: {val:.6f} (default={spec.default:.6f})")

    return calibrated, loss_history


def apply_calibrated_params(base_params: Parameters, calibrated: Dict[str, float]) -> Parameters:
    """Apply calibrated parameter values to a Parameters object."""
    params = Parameters(**base_params.to_dict())
    for name, value in calibrated.items():
        spec = DEFAULT_PARAM_SPECS[name]
        if spec.index == -1:
            # Functional parameter - set on Parameters directly
            setattr(params, name, value)
        elif spec.index is None:
            setattr(params, spec.jax_field, value)
        else:
            arr = getattr(params, spec.jax_field)
            if isinstance(arr, (list, tuple)):
                arr = list(arr)
                arr[spec.index] = value
                setattr(params, spec.jax_field, arr)
    return params


# ============================================================================
# MAIN
# ============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Calibrate compartmental model")
    parser.add_argument("--baseline-only", action="store_true",
                        help="Only run baseline comparison, no calibration")
    parser.add_argument("--iters", type=int, default=500,
                        help="Max L-BFGS-B iterations (default 500)")
    parser.add_argument("--years", type=int, default=10,
                        help="Equilibrium simulation years (default 10)")
    parser.add_argument("--targets", type=str, default=None,
                        help="Path to targets JSON")
    parser.add_argument("--output", type=str, default="calibration_output",
                        help="Output directory")
    args = parser.parse_args()

    # Find targets file
    if args.targets:
        targets_path = args.targets
    else:
        targets_path = str(Path(__file__).parent / "emod_targets_age_biting.json")

    print(f"Loading targets from: {targets_path}")
    scenarios, metadata = load_targets(targets_path)
    targets = targets_to_arrays(scenarios)
    print(f"Loaded {len(targets['eirs'])} EIR levels: {list(targets['eirs'])}")
    print(f"Metadata: {metadata}")

    params = Parameters()

    # Baseline comparison
    baseline_metrics = run_baseline_comparison(targets, params)

    if args.baseline_only:
        return

    # Run calibration
    calibrated, loss_history = run_calibration(
        targets, params,
        n_iterations=args.iters,
        years=args.years,
    )

    # Apply calibrated params and re-evaluate
    cal_params = apply_calibrated_params(params, calibrated)
    print("\n\nPOST-CALIBRATION COMPARISON:")
    post_metrics = run_baseline_comparison(targets, cal_params)

    # Save results
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "calibrated_parameters": calibrated,
        "loss_history": loss_history,
        "baseline_metrics": baseline_metrics,
        "post_calibration_metrics": post_metrics,
        "settings": {
            "optimizer": "L-BFGS-B",
            "n_iterations": args.iters,
            "years": args.years,
            "targets_file": targets_path,
        },
    }

    output_file = output_dir / "calibration_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
