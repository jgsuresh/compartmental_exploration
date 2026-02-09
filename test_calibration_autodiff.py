"""
Tests for autodiff-based calibration.

Run with: python -m pytest compartmental_exploration/test_calibration_autodiff.py -v
Or directly: python compartmental_exploration/test_calibration_autodiff.py
"""

import numpy as np
import sys
from pathlib import Path

# Check dependencies
def check_dependencies():
    """Check if required dependencies are available."""
    missing = []
    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        missing.append("jax")
    try:
        import optax
    except ImportError:
        missing.append("optax")
    return missing


def test_param_spec_completeness():
    """Test that DEFAULT_PARAM_SPECS covers key parameters."""
    from .calibration_autodiff import DEFAULT_PARAM_SPECS

    expected_params = [
        "immunity_protection_M",
        "immunity_protection_H",
        "base_clearance_rate",
        "infectiousness_early_L",
        "infectiousness_late_L",
    ]

    for param in expected_params:
        assert param in DEFAULT_PARAM_SPECS, f"Missing parameter: {param}"

    print("PASS: DEFAULT_PARAM_SPECS contains all expected parameters")


def test_bound_transformations():
    """Test that bound transformations are invertible."""
    import jax.numpy as jnp
    from .calibration_autodiff import to_constrained, to_unconstrained

    lower = jnp.array([0.1, 0.01, 0.0])
    upper = jnp.array([0.9, 0.5, 1.0])
    x_original = jnp.array([0.3, 0.1, 0.5])

    # Transform to unconstrained and back
    y = to_unconstrained(x_original, lower, upper)
    x_recovered = to_constrained(y, lower, upper)

    assert jnp.allclose(x_original, x_recovered, atol=1e-5), \
        f"Transform not invertible: {x_original} != {x_recovered}"

    print("PASS: Bound transformations are invertible")


def test_update_jax_params():
    """Test that update_jax_params correctly updates parameters."""
    import jax.numpy as jnp
    from .calibration_autodiff import (
        update_jax_params,
        DEFAULT_PARAM_SPECS,
        ParamSpec,
    )
    from .model_jax import params_to_jax
    from .parameters import Parameters

    # Create base params
    params = Parameters()
    base_jax_params = params_to_jax(params, target_eir=50.0)

    # Define test param specs
    param_specs = [
        DEFAULT_PARAM_SPECS["immunity_protection_M"],
        DEFAULT_PARAM_SPECS["base_clearance_rate"],
    ]

    # Create param vector with different values
    param_vector = jnp.array([0.45, 0.008])

    # Update params
    updated_params = update_jax_params(base_jax_params, param_vector, param_specs)

    # Verify scalar param was updated
    assert abs(updated_params.base_clearance_rate - 0.008) < 1e-6, \
        f"Scalar update failed: {updated_params.base_clearance_rate}"

    # Verify array param was updated at correct index
    assert abs(updated_params.immunity_protection[1] - 0.45) < 1e-6, \
        f"Array update failed: {updated_params.immunity_protection[1]}"

    # Verify other indices unchanged
    assert abs(updated_params.immunity_protection[0] - base_jax_params.immunity_protection[0]) < 1e-6, \
        "Array index 0 was incorrectly modified"

    print("PASS: update_jax_params correctly updates parameters")


def test_objective_is_differentiable():
    """Test that the objective function can be differentiated."""
    import jax
    import jax.numpy as jnp
    from .calibration_autodiff import (
        objective_autodiff,
        DEFAULT_PARAM_SPECS,
        create_param_vector,
        compute_gradient_safe,
    )
    from .model_jax import params_to_jax
    from .parameters import Parameters

    # Create base params
    params = Parameters()
    base_jax_params = params_to_jax(params, target_eir=50.0)

    # Select params to calibrate
    param_names = ["immunity_protection_M", "immunity_protection_H"]
    param_specs = tuple(DEFAULT_PARAM_SPECS[name] for name in param_names)

    # Create param vector
    param_vector = create_param_vector(list(param_specs), use_defaults=True)

    # Use higher EIRs where autodiff works reliably
    # (Low EIRs cause zero-infection equilibrium which makes gradients undefined)
    target_eirs = jnp.array([50.0, 100.0])
    target_prevs = jnp.array([
        [0.55, 0.65, 0.45, 0.35],  # EIR 50
        [0.65, 0.75, 0.55, 0.45],  # EIR 100
    ])

    # Test forward pass
    loss = objective_autodiff(
        param_vector, base_jax_params, param_specs,
        target_eirs, target_prevs, years=10, n_steps=50
    )

    assert not jnp.isnan(loss), "Loss is NaN"
    assert loss >= 0, f"Loss should be non-negative: {loss}"
    print(f"  Forward pass loss: {float(loss):.6f}")

    # Test gradient computation using safe method
    loss_fn = lambda x: objective_autodiff(
        x, base_jax_params, param_specs, target_eirs, target_prevs,
        years=10, n_steps=50
    )
    grad = compute_gradient_safe(loss_fn, param_vector)

    assert not jnp.any(jnp.isnan(grad)), "Gradient contains NaN"
    assert grad.shape == param_vector.shape, "Gradient shape mismatch"
    print(f"  Gradient computed: {grad}")

    print("PASS: Objective function is differentiable")


def test_gradient_accuracy():
    """Test that autodiff gradients match finite differences."""
    import jax.numpy as jnp
    from .calibration_autodiff import (
        verify_gradient,
        DEFAULT_PARAM_SPECS,
    )
    from .model_jax import params_to_jax
    from .parameters import Parameters

    params = Parameters()
    base_jax_params = params_to_jax(params, target_eir=50.0)

    # Use parameters with similar scales for reliable gradient verification.
    # base_clearance_rate has a very small scale (~0.005) which causes numerical
    # precision issues with fixed epsilon finite differences.
    param_names = ["immunity_protection_M", "immunity_protection_H"]

    # Use higher EIRs where autodiff works reliably
    target_eirs = np.array([50.0, 100.0])
    target_prevs = np.array([
        [0.55, 0.65, 0.45, 0.35],  # EIR 50
        [0.65, 0.75, 0.55, 0.45],  # EIR 100
    ])

    errors = verify_gradient(
        base_jax_params, param_names, target_eirs, target_prevs, eps=1e-4
    )

    for name, err in errors.items():
        print(f"  {name}: relative error = {err:.6f}")
        assert err < 0.1, f"Gradient error too large for {name}: {err}"

    print("PASS: Gradients match finite differences")


def test_calibration_reduces_loss():
    """Test that calibration actually reduces the loss."""
    import jax.numpy as jnp
    from .calibration_autodiff import (
        calibrate_with_autodiff,
        objective_autodiff,
        DEFAULT_PARAM_SPECS,
        create_param_vector,
    )
    from .model_jax import params_to_jax
    from .parameters import Parameters

    params = Parameters()
    base_jax_params = params_to_jax(params, target_eir=50.0)

    param_names = ["immunity_protection_M", "immunity_protection_H"]
    param_specs = tuple(DEFAULT_PARAM_SPECS[name] for name in param_names)

    # Use higher EIRs where autodiff works reliably
    target_eirs = np.array([50.0, 100.0, 200.0])
    target_prevs = np.array([
        [0.50, 0.60, 0.42, 0.32],  # EIR 50
        [0.60, 0.70, 0.50, 0.40],  # EIR 100
        [0.68, 0.78, 0.58, 0.48],  # EIR 200
    ])

    # Get initial loss
    initial_params = create_param_vector(list(param_specs), use_defaults=True)
    initial_loss = float(objective_autodiff(
        initial_params, base_jax_params, param_specs,
        jnp.array(target_eirs), jnp.array(target_prevs),
        years=10, n_steps=50
    ))
    print(f"  Initial loss: {initial_loss:.6f}")

    # Run calibration (short run for testing - fewer iterations)
    result = calibrate_with_autodiff(
        base_jax_params=base_jax_params,
        target_eirs=target_eirs,
        target_prevalences=target_prevs,
        param_names=param_names,
        n_iterations=20,
        learning_rate=0.05,
        patience=10,
        verbose=False,
    )

    print(f"  Final loss: {result.loss:.6f}")
    print(f"  Iterations: {result.n_iterations}")

    assert result.loss < initial_loss, \
        f"Calibration did not reduce loss: {result.loss} >= {initial_loss}"

    print("PASS: Calibration reduces loss")


def test_calibrator_autodiff_class():
    """Test the CalibratorAutodiff class interface."""
    from .calibration import (
        CalibratorAutodiff,
        create_example_targets,
    )

    targets = create_example_targets()
    calibrator = CalibratorAutodiff(targets=targets)

    assert calibrator._autodiff_available, "Autodiff should be available"

    # Select parameters
    calibrator.param_names = ["immunity_protection_M", "immunity_protection_H"]

    # Run calibration (short run for testing - fewer iterations)
    result = calibrator.calibrate(
        maxiter=15,
        learning_rate=0.05,
        patience=10,
        verbose=False,
    )

    assert result is not None, "Calibration returned None"
    assert len(result) == 2, f"Expected 2 params, got {len(result)}"
    assert calibrator.best_objective < float('inf'), "Objective not set"

    print(f"  Final loss: {calibrator.best_objective:.6f}")
    print(f"  Parameters: {result}")

    print("PASS: CalibratorAutodiff class works correctly")


def run_all_tests():
    """Run all tests."""
    missing = check_dependencies()
    if missing:
        print(f"Missing dependencies: {missing}")
        print("Install with: pip install jax optax")
        return False

    print("\n=== Testing Autodiff Calibration ===\n")

    tests = [
        ("Param spec completeness", test_param_spec_completeness),
        ("Bound transformations", test_bound_transformations),
        ("Update JAX params", test_update_jax_params),
        ("Objective differentiability", test_objective_is_differentiable),
        ("Gradient accuracy", test_gradient_accuracy),
        ("Calibration reduces loss", test_calibration_reduces_loss),
        ("CalibratorAutodiff class", test_calibrator_autodiff_class),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        print(f"\n--- {name} ---")
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"FAIL: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print(f"\n=== Results: {passed} passed, {failed} failed ===")
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
