"""
Verification tests for JAX implementation.

This module provides tests to:
1. Verify JAX derivatives match Numba implementation
2. Benchmark JAX vs scipy performance
3. Validate calibration results between backends
"""

import time
import numpy as np

# Check if JAX is available
try:
    import jax
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False
    print("JAX not available. Install with: pip install jax jaxlib")


def test_derivatives_match():
    """
    Verify JAX derivatives match Numba implementation.

    Compares derivative outputs on the same input state.
    """
    if not JAX_AVAILABLE:
        print("SKIP: JAX not available")
        return False

    from .parameters import Parameters
    from .dynamics import compute_derivatives, initialize_state
    from .dynamics_jax import compute_derivatives_jax, initialize_state_jax
    from .model_jax import params_to_jax

    print("Testing derivative computation match...")

    params = Parameters()
    target_eir = 50.0

    # Initialize state using original function
    y0_np = initialize_state(params, initial_prevalence=0.2)

    # Convert to JAX
    y0_jax = jnp.array(y0_np)
    jax_params = params_to_jax(params, target_eir)

    # Compute derivatives with both methods
    dy_numba = compute_derivatives(0.0, y0_np, params, {})
    dy_jax = np.array(compute_derivatives_jax(y0_jax, 0.0, jax_params))

    # Compare
    max_abs_diff = np.max(np.abs(dy_numba - dy_jax))
    max_rel_diff = np.max(np.abs(dy_numba - dy_jax) / (np.abs(dy_numba) + 1e-10))

    print(f"  Max absolute difference: {max_abs_diff:.2e}")
    print(f"  Max relative difference: {max_rel_diff:.2e}")

    # Allow some numerical tolerance
    if max_rel_diff < 1e-3:
        print("  PASS: Derivatives match within tolerance")
        return True
    else:
        print("  FAIL: Derivatives differ significantly")
        # Show which compartments differ most
        diff = np.abs(dy_numba - dy_jax)
        worst_idx = np.argsort(diff)[-5:]
        print(f"  Worst compartments: {worst_idx}")
        print(f"  Numba values: {dy_numba[worst_idx]}")
        print(f"  JAX values: {dy_jax[worst_idx]}")
        return False


def test_equilibrium_match():
    """
    Verify JAX and scipy reach similar equilibrium states.
    """
    if not JAX_AVAILABLE:
        print("SKIP: JAX not available")
        return False

    from .parameters import Parameters
    from .model import CompartmentalMalariaModel
    from .model_jax import CompartmentalMalariaModelJAX

    print("Testing equilibrium state match...")

    params = Parameters()
    target_eir = 50.0
    years = 20

    # Run scipy model
    params.base_larval_capacity = target_eir * 2000
    model_scipy = CompartmentalMalariaModel(params)
    model_scipy.initialize(initial_prevalence=0.2)
    outputs_scipy = model_scipy.run(duration_days=years * 365, dt_output=30)
    prev_scipy = outputs_scipy["prevalence"][-1]

    # Run JAX model
    model_jax = CompartmentalMalariaModelJAX(params)
    model_jax.initialize(initial_prevalence=0.2, target_eir=target_eir)
    outputs_jax = model_jax.run_to_equilibrium(years=years, target_eir=target_eir)
    prev_jax = outputs_jax["prevalence"]

    print(f"  Scipy prevalence: {prev_scipy:.4f}")
    print(f"  JAX prevalence: {prev_jax:.4f}")
    print(f"  Difference: {abs(prev_scipy - prev_jax):.4f}")

    # Allow 10% relative difference (ODE solvers can differ)
    if abs(prev_scipy - prev_jax) / prev_scipy < 0.1:
        print("  PASS: Equilibria match within 10%")
        return True
    else:
        print("  FAIL: Equilibria differ by more than 10%")
        return False


def benchmark_single_run():
    """
    Benchmark JAX vs scipy for a single model run.
    """
    if not JAX_AVAILABLE:
        print("SKIP: JAX not available")
        return None

    from .parameters import Parameters
    from .model import CompartmentalMalariaModel
    from .model_jax import CompartmentalMalariaModelJAX

    print("Benchmarking single model run...")

    params = Parameters()
    target_eir = 50.0
    years = 30
    n_runs = 3

    # Warm up JAX (JIT compilation)
    print("  Warming up JAX...")
    model_jax = CompartmentalMalariaModelJAX(params)
    model_jax.initialize(initial_prevalence=0.2, target_eir=target_eir)
    _ = model_jax.run_to_equilibrium(years=years, target_eir=target_eir)

    # Benchmark JAX
    jax_times = []
    for i in range(n_runs):
        model_jax = CompartmentalMalariaModelJAX(params)
        model_jax.initialize(initial_prevalence=0.2, target_eir=target_eir)
        start = time.perf_counter()
        _ = model_jax.run_to_equilibrium(years=years, target_eir=target_eir)
        jax_times.append(time.perf_counter() - start)

    # Benchmark scipy
    scipy_times = []
    params.base_larval_capacity = target_eir * 2000
    for i in range(n_runs):
        model_scipy = CompartmentalMalariaModel(params)
        model_scipy.initialize(initial_prevalence=0.2)
        start = time.perf_counter()
        _ = model_scipy.run(duration_days=years * 365, dt_output=30)
        scipy_times.append(time.perf_counter() - start)

    jax_mean = np.mean(jax_times)
    scipy_mean = np.mean(scipy_times)
    speedup = scipy_mean / jax_mean

    print(f"  JAX time: {jax_mean:.3f}s (std: {np.std(jax_times):.3f}s)")
    print(f"  Scipy time: {scipy_mean:.3f}s (std: {np.std(scipy_times):.3f}s)")
    print(f"  Speedup: {speedup:.1f}x")

    return {
        "jax_mean": jax_mean,
        "scipy_mean": scipy_mean,
        "speedup": speedup,
    }


def benchmark_batched_runs():
    """
    Benchmark JAX batched evaluation vs sequential.
    """
    if not JAX_AVAILABLE:
        print("SKIP: JAX not available")
        return None

    from .parameters import Parameters
    from .model_jax import run_scenarios_sequential, CompartmentalMalariaModelJAX

    print("Benchmarking batched evaluation...")

    params = Parameters()
    eirs = [5.0, 10.0, 25.0, 50.0, 100.0, 200.0]
    years = 30
    n_runs = 3

    # Warm up
    print("  Warming up...")
    _ = run_scenarios_sequential(params, eirs[:2], years=10)

    # Benchmark sequential JAX
    seq_times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        _ = run_scenarios_sequential(params, eirs, years=years)
        seq_times.append(time.perf_counter() - start)

    seq_mean = np.mean(seq_times)

    print(f"  Sequential JAX ({len(eirs)} scenarios): {seq_mean:.3f}s")
    print(f"  Per-scenario time: {seq_mean/len(eirs):.3f}s")

    return {
        "n_scenarios": len(eirs),
        "total_time": seq_mean,
        "per_scenario_time": seq_mean / len(eirs),
    }


def benchmark_calibration():
    """
    Benchmark calibration with JAX vs scipy backends.
    """
    if not JAX_AVAILABLE:
        print("SKIP: JAX not available")
        return None

    from .calibration import create_example_targets, Calibrator, CalibratorJAX

    print("Benchmarking calibration (5 iterations)...")

    targets = create_example_targets()
    # Use small subset for quick benchmark
    targets.eir_prevalence_curve = targets.eir_prevalence_curve[:3]

    # Benchmark JAX calibrator
    print("  Running JAX calibrator...")
    calibrator_jax = CalibratorJAX(targets=targets)
    calibrator_jax.select_parameters(by_priority=1)
    start = time.perf_counter()
    _ = calibrator_jax.calibrate(maxiter=5, verbose=False)
    jax_time = time.perf_counter() - start

    # Benchmark scipy calibrator
    print("  Running scipy calibrator...")
    calibrator_scipy = Calibrator(targets=targets)
    calibrator_scipy.select_parameters(by_priority=1)
    start = time.perf_counter()
    _ = calibrator_scipy.calibrate(maxiter=5, verbose=False)
    scipy_time = time.perf_counter() - start

    speedup = scipy_time / jax_time

    print(f"  JAX calibration time: {jax_time:.1f}s")
    print(f"  Scipy calibration time: {scipy_time:.1f}s")
    print(f"  Speedup: {speedup:.1f}x")

    return {
        "jax_time": jax_time,
        "scipy_time": scipy_time,
        "speedup": speedup,
    }


def run_all_tests():
    """Run all verification tests."""
    print("=" * 60)
    print("JAX Implementation Verification Tests")
    print("=" * 60)

    if not JAX_AVAILABLE:
        print("\nERROR: JAX is not available. Install with:")
        print("  pip install jax jaxlib")
        return

    results = {}

    print("\n1. Testing derivative computation...")
    print("-" * 40)
    results["derivatives_match"] = test_derivatives_match()

    print("\n2. Testing equilibrium match...")
    print("-" * 40)
    results["equilibrium_match"] = test_equilibrium_match()

    print("\n3. Benchmarking single run...")
    print("-" * 40)
    results["single_run"] = benchmark_single_run()

    print("\n4. Benchmarking batched runs...")
    print("-" * 40)
    results["batched_runs"] = benchmark_batched_runs()

    print("\n5. Benchmarking calibration...")
    print("-" * 40)
    results["calibration"] = benchmark_calibration()

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Derivatives match: {'PASS' if results['derivatives_match'] else 'FAIL'}")
    print(f"Equilibrium match: {'PASS' if results['equilibrium_match'] else 'FAIL'}")

    if results["single_run"]:
        print(f"Single run speedup: {results['single_run']['speedup']:.1f}x")

    if results["calibration"]:
        print(f"Calibration speedup: {results['calibration']['speedup']:.1f}x")

    return results


if __name__ == "__main__":
    run_all_tests()
