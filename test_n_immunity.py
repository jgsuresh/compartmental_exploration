"""
Quick test script to verify n_immunity changes.
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

def test_functional_parameter_generation():
    """Test that functional parameters generate correct arrays."""
    from compartmental_exploration.parameters import Parameters

    # Test with default n_immunity=5
    params = Parameters()
    assert params.n_immunity == 5, f"Expected n_immunity=5, got {params.n_immunity}"

    imm_arrays = params.generate_immunity_arrays()

    print("Testing n_immunity=5:")
    print(f"  immunity_protection: {imm_arrays['immunity_protection']}")
    print(f"  immunity_clearance_mult: {imm_arrays['immunity_clearance_mult']}")
    print(f"  infectiousness_early: {imm_arrays['infectiousness_early']}")

    # Verify array lengths
    for key, arr in imm_arrays.items():
        assert len(arr) == 5, f"Array {key} has wrong length: {len(arr)}"

    # Test with n_immunity=3 for backward compatibility
    params3 = Parameters(n_immunity=3)
    imm_arrays3 = params3.generate_immunity_arrays()

    print("\nTesting n_immunity=3:")
    print(f"  immunity_protection: {imm_arrays3['immunity_protection']}")
    print(f"  immunity_clearance_mult: {imm_arrays3['immunity_clearance_mult']}")

    for key, arr in imm_arrays3.items():
        assert len(arr) == 3, f"Array {key} has wrong length: {len(arr)}"

    print("\nFunctional parameter generation test PASSED!")


def test_jax_params_creation():
    """Test JAXParams creation with variable n_immunity."""
    from compartmental_exploration.parameters import Parameters
    from compartmental_exploration.model_jax import params_to_jax
    from compartmental_exploration.dynamics_jax import compute_state_size

    # Test with n_immunity=5
    params5 = Parameters(n_immunity=5)
    jax_params5 = params_to_jax(params5, target_eir=50.0)

    print("\nTesting JAXParams creation with n_immunity=5:")
    print(f"  jax_params.n_immunity: {jax_params5.n_immunity}")
    print(f"  immunity_protection shape: {jax_params5.immunity_protection.shape}")
    print(f"  Expected state size: {compute_state_size(5)}")

    assert jax_params5.n_immunity == 5
    assert jax_params5.immunity_protection.shape == (5,)

    # Test with n_immunity=3
    params3 = Parameters(n_immunity=3)
    jax_params3 = params_to_jax(params3, target_eir=50.0)

    print("\nTesting JAXParams creation with n_immunity=3:")
    print(f"  jax_params.n_immunity: {jax_params3.n_immunity}")
    print(f"  immunity_protection shape: {jax_params3.immunity_protection.shape}")
    print(f"  Expected state size: {compute_state_size(3)}")

    assert jax_params3.n_immunity == 3
    assert jax_params3.immunity_protection.shape == (3,)

    print("\nJAXParams creation test PASSED!")


def test_state_initialization():
    """Test state initialization with variable n_immunity."""
    import jax.numpy as jnp
    from compartmental_exploration.dynamics_jax import initialize_state_jax, compute_state_size

    print("\nTesting state initialization:")

    # Test with n_immunity=5
    state5 = initialize_state_jax(
        population=10000.0,
        initial_prevalence=0.1,
        n_immunity=5,
    )
    expected_size5 = compute_state_size(5)  # 4*5*(1+2*3)+4 = 4*5*7+4 = 144
    print(f"  n_immunity=5: state size = {len(state5)}, expected = {expected_size5}")
    assert len(state5) == expected_size5

    # Test with n_immunity=3
    state3 = initialize_state_jax(
        population=10000.0,
        initial_prevalence=0.1,
        n_immunity=3,
    )
    expected_size3 = compute_state_size(3)  # 4*3*(1+2*3)+4 = 4*3*7+4 = 88
    print(f"  n_immunity=3: state size = {len(state3)}, expected = {expected_size3}")
    assert len(state3) == expected_size3

    print("\nState initialization test PASSED!")


def test_model_run():
    """Test a quick model run with n_immunity=5."""
    import jax.numpy as jnp
    from compartmental_exploration.parameters import Parameters
    from compartmental_exploration.model_jax import params_to_jax
    from compartmental_exploration.dynamics_jax import initialize_state_jax
    from compartmental_exploration.dynamics_jax_vectorized import run_model_vectorized, compute_prevalence_vectorized

    print("\nTesting model run with n_immunity=5:")

    params = Parameters(n_immunity=5)
    jax_params = params_to_jax(params, target_eir=50.0)

    y0 = initialize_state_jax(
        population=10000.0,
        initial_prevalence=0.1,
        n_immunity=5,
    )

    print(f"  Initial state size: {len(y0)}")
    print(f"  Initial prevalence: {compute_prevalence_vectorized(y0, 5):.3f}")

    # Run for 1 year to verify it works
    t_span = (0.0, 365.0)
    final_state = run_model_vectorized(y0, t_span, jax_params, n_steps=50)

    print(f"  Final state size: {len(final_state)}")
    final_prev = compute_prevalence_vectorized(final_state, 5)
    print(f"  Final prevalence after 1 year: {final_prev:.3f}")

    # Check that prevalence is reasonable
    assert 0 < final_prev < 1, f"Unreasonable prevalence: {final_prev}"
    assert len(final_state) == len(y0), "State size changed during simulation"

    print("\nModel run test PASSED!")


def test_calibration_update():
    """Test that calibration param update works with functional params."""
    import jax.numpy as jnp
    from compartmental_exploration.parameters import Parameters
    from compartmental_exploration.model_jax import params_to_jax
    from compartmental_exploration.calibration_autodiff import (
        DEFAULT_PARAM_SPECS,
        update_jax_params,
        create_param_vector,
    )

    print("\nTesting calibration parameter update:")

    params = Parameters(n_immunity=5)
    base_jax_params = params_to_jax(params, target_eir=50.0)

    # Get specs for functional params only
    func_specs = [
        DEFAULT_PARAM_SPECS["immunity_protection_max"],
        DEFAULT_PARAM_SPECS["immunity_protection_rate"],
        DEFAULT_PARAM_SPECS["immunity_clearance_low"],
        DEFAULT_PARAM_SPECS["immunity_clearance_high"],
    ]

    # Create param vector with modified values
    param_vector = jnp.array([0.8, 4.0, 1.2, 4.0])  # Modified from defaults

    # Update params
    updated_params = update_jax_params(base_jax_params, param_vector, func_specs)

    print(f"  Original immunity_protection: {base_jax_params.immunity_protection}")
    print(f"  Updated immunity_protection: {updated_params.immunity_protection}")

    # Verify arrays were regenerated
    assert not jnp.allclose(
        base_jax_params.immunity_protection,
        updated_params.immunity_protection
    ), "Arrays should have changed"

    print("\nCalibration update test PASSED!")


if __name__ == "__main__":
    test_functional_parameter_generation()
    test_jax_params_creation()
    test_state_initialization()
    test_model_run()
    test_calibration_update()

    print("\n" + "="*50)
    print("ALL TESTS PASSED!")
    print("="*50)
