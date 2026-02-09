"""Run calibration against emodlib targets."""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from compartmental_exploration.calibration import calibrate_to_emodlib

if __name__ == "__main__":
    targets_dir = os.path.join(os.path.dirname(__file__), "calibration_targets")
    output_dir = os.path.join(os.path.dirname(__file__), "calibration_output")

    print(f"Targets dir: {targets_dir}")
    print(f"Output dir: {output_dir}")

    params, metrics = calibrate_to_emodlib(
        targets_dir=targets_dir,
        output_dir=output_dir,
        param_priority=1,
        maxiter=10,
        verbose=True
    )

    print("\n=== Final Results ===")
    print("Validation metrics:", metrics)
