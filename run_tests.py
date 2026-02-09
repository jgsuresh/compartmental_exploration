"""
Standalone test script for JAX implementation verification.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time
import numpy as np

# Check if JAX is available
try:
    import jax
    import jax.numpy as jnp
    JAX_AVAILABLE = True
    print(f"JAX version: {jax.__version__}")
except ImportError:
    JAX_AVAILABLE = False
    print("JAX not available. Install with: pip install jax jaxlib")
    sys.exit(1)


def test_derivatives_match():
    """Verify JAX derivatives match Numba implementation."""
    # Import as submodules to handle relative imports in the package
    import importlib.util
    import os

    base_dir = os.path.dirname(os.path.abspath(__file__))

    # Load parameters module
    spec = importlib.util.spec_from_file_location("parameters", os.path.join(base_dir, "parameters.py"))
    parameters = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parameters)
    Parameters = parameters.Parameters

    # Load dynamics module
    spec = importlib.util.spec_from_file_location("dynamics", os.path.join(base_dir, "dynamics.py"))
    dynamics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dynamics)
    compute_derivatives = dynamics.compute_derivatives
    initialize_state = dynamics.initialize_state

    # Load dynamics_jax module
    spec = importlib.util.spec_from_file_location("dynamics_jax", os.path.join(base_dir, "dynamics_jax.py"))
    dynamics_jax = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dynamics_jax)
    compute_derivatives_jax = dynamics_jax.compute_derivatives_jax

    # Load model_jax module
    spec = importlib.util.spec_from_file_location("model_jax", os.path.join(base_dir, "model_jax.py"))
    model_jax_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model_jax_mod)
    params_to_jax = model_jax_mod.params_to_jax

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
    if max_rel_diff < 0.1:  # 10% tolerance for different ODE dynamics
        print("  PASS: Derivatives match within tolerance")
        return True
    else:
        print("  WARNING: Derivatives differ (may be due to implementation differences)")
        # Show which compartments differ most
        diff = np.abs(dy_numba - dy_jax)
        worst_idx = np.argsort(diff)[-5:]
        print(f"  Worst compartments: {worst_idx}")
        print(f"  Numba values: {dy_numba[worst_idx]}")
        print(f"  JAX values: {dy_jax[worst_idx]}")
        return False


def test_equilibrium_match():
    """Verify JAX and scipy reach similar equilibrium states."""
    from parameters import Parameters
    from model import CompartmentalMalariaModel
    from model_jax import CompartmentalMalariaModelJAX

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
    params2 = Parameters()  # Fresh params
    model_jax = CompartmentalMalariaModelJAX(params2)
    model_jax.initialize(initial_prevalence=0.2, target_eir=target_eir)
    outputs_jax = model_jax.run_to_equilibrium(years=years, target_eir=target_eir)
    prev_jax = outputs_jax["prevalence"]

    print(f"  Scipy prevalence: {prev_scipy:.4f}")
    print(f"  JAX prevalence: {prev_jax:.4f}")
    print(f"  Difference: {abs(prev_scipy - prev_jax):.4f}")

    # Allow 20% relative difference (ODE solvers can differ due to different methods)
    if abs(prev_scipy - prev_jax) / max(prev_scipy, 0.01) < 0.2:
        print("  PASS: Equilibria match within 20%")
        return True
    else:
        print("  FAIL: Equilibria differ by more than 20%")
        return False


def benchmark_single_run():
    """Benchmark JAX vs scipy for a single model run."""
    from parameters import Parameters
    from model import CompartmentalMalariaModel
    from model_jax import CompartmentalMalariaModelJAX

    print("Benchmarking single model run...")

    params = Parameters()
    target_eir = 50.0
    years = 30
    n_runs = 3

    # Warm up JAX (JIT compilation)
    print("  Warming up JAX (JIT compilation)...")
    model_jax = CompartmentalMalariaModelJAX(params)
    model_jax.initialize(initial_prevalence=0.2, target_eir=target_eir)
    _ = model_jax.run_to_equilibrium(years=years, target_eir=target_eir)

    # Benchmark JAX
    print("  Running JAX benchmark...")
    jax_times = []
    for i in range(n_runs):
        params_j = Parameters()
        model_jax = CompartmentalMalariaModelJAX(params_j)
        model_jax.initialize(initial_prevalence=0.2, target_eir=target_eir)
        start = time.perf_counter()
        _ = model_jax.run_to_equilibrium(years=years, target_eir=target_eir)
        jax_times.append(time.perf_counter() - start)

    # Benchmark scipy
    print("  Running scipy benchmark...")
    scipy_times = []
    for i in range(n_runs):
        params_s = Parameters()
        params_s.base_larval_capacity = target_eir * 2000
        model_scipy = CompartmentalMalariaModel(params_s)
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


def benchmark_multi_scenario():
    """Benchmark multiple EIR scenarios."""
    from parameters import Parameters
    from model import CompartmentalMalariaModel
    from model_jax import run_scenarios_sequential

    print("Benchmarking multi-scenario evaluation...")

    params = Parameters()
    eirs = [5.0, 10.0, 25.0, 50.0, 100.0, 200.0]
    years = 30

    # Warm up
    print("  Warming up...")
    _ = run_scenarios_sequential(params, eirs[:2], years=10)

    # Benchmark JAX sequential
    print("  Running JAX multi-scenario...")
    start = time.perf_counter()
    results_jax = run_scenarios_sequential(params, eirs, years=years)
    jax_time = time.perf_counter() - start

    # Benchmark scipy sequential
    print("  Running scipy multi-scenario...")
    start = time.perf_counter()
    results_scipy = []
    for eir in eirs:
        p = Parameters()
        p.base_larval_capacity = eir * 2000
        model = CompartmentalMalariaModel(p)
        model.initialize(initial_prevalence=0.2)
        out = model.run(duration_days=years * 365, dt_output=30)
        results_scipy.append({
            'target_eir': eir,
            'prevalence': out['prevalence'][-1]
        })
    scipy_time = time.perf_counter() - start

    speedup = scipy_time / jax_time

    print(f"  JAX time ({len(eirs)} scenarios): {jax_time:.2f}s")
    print(f"  Scipy time ({len(eirs)} scenarios): {scipy_time:.2f}s")
    print(f"  Speedup: {speedup:.1f}x")

    # Compare results
    print("\n  Prevalence comparison:")
    print(f"  {'EIR':>6} | {'JAX':>8} | {'Scipy':>8} | {'Diff':>8}")
    print(f"  {'-'*6} | {'-'*8} | {'-'*8} | {'-'*8}")
    for rj, rs in zip(results_jax, results_scipy):
        diff = abs(rj['prevalence'] - rs['prevalence'])
        print(f"  {rj['target_eir']:>6.0f} | {rj['prevalence']:>8.4f} | {rs['prevalence']:>8.4f} | {diff:>8.4f}")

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

    results = {}

    print("\n1. Testing derivative computation...")
    print("-" * 40)
    try:
        results["derivatives_match"] = test_derivatives_match()
    except Exception as e:
        print(f"  ERROR: {e}")
        results["derivatives_match"] = False

    print("\n2. Testing equilibrium match...")
    print("-" * 40)
    try:
        results["equilibrium_match"] = test_equilibrium_match()
    except Exception as e:
        print(f"  ERROR: {e}")
        results["equilibrium_match"] = False

    print("\n3. Benchmarking single run...")
    print("-" * 40)
    try:
        results["single_run"] = benchmark_single_run()
    except Exception as e:
        print(f"  ERROR: {e}")
        results["single_run"] = None

    print("\n4. Benchmarking multi-scenario...")
    print("-" * 40)
    try:
        results["multi_scenario"] = benchmark_multi_scenario()
    except Exception as e:
        print(f"  ERROR: {e}")
        results["multi_scenario"] = None

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Derivatives match: {'PASS' if results.get('derivatives_match') else 'FAIL/SKIP'}")
    print(f"Equilibrium match: {'PASS' if results.get('equilibrium_match') else 'FAIL/SKIP'}")

    if results.get("single_run"):
        print(f"Single run speedup: {results['single_run']['speedup']:.1f}x")

    if results.get("multi_scenario"):
        print(f"Multi-scenario speedup: {results['multi_scenario']['speedup']:.1f}x")

    return results


if __name__ == "__main__":
    run_all_tests()
