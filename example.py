"""
Example usage of the compartmental malaria model.

Run with: python -m compartmental_exploration.example
"""

import numpy as np
import matplotlib.pyplot as plt

from .model import CompartmentalMalariaModel
from .parameters import Parameters
from .interventions import ITN, IRS, Vaccine
from .outputs import summarize_state


def run_baseline_example():
    """Run a simple baseline simulation."""
    print("=" * 60)
    print("Baseline Simulation (no interventions)")
    print("=" * 60)

    # Create model with default parameters
    params = Parameters()
    model = CompartmentalMalariaModel(params)

    # Initialize with 10% prevalence
    model.initialize(initial_prevalence=0.1)

    # Run for 10 years
    results = model.run(duration_days=10 * 365, dt_output=30)

    # Print summary
    print(f"\nFinal state after 10 years:")
    summary = model.get_state_summary()
    for key, value in summary.items():
        print(f"  {key}: {value:.4f}")

    return results


def run_intervention_example():
    """Run simulation with ITN intervention."""
    print("\n" + "=" * 60)
    print("ITN Intervention Simulation")
    print("=" * 60)

    params = Parameters()
    model = CompartmentalMalariaModel(params)
    model.initialize(initial_prevalence=0.3)

    # Run 5 years baseline
    print("\nRunning 5 years baseline...")
    results_baseline = model.run(duration_days=5 * 365, dt_output=30)

    # Add ITN at 80% coverage
    print("Deploying ITNs at 80% coverage...")
    model.add_intervention("ITN_campaign", ITN(
        deploy_day=5 * 365,
        coverage=0.8,
        usage=0.8,
        initial_blocking=0.6,
        initial_killing=0.4,
    ))

    # Run 5 more years with intervention
    results_intervention = model.run(duration_days=5 * 365, dt_output=30)

    # Compare
    print(f"\nPrevalence before ITN: {results_baseline['prevalence'][-1]:.3f}")
    print(f"Prevalence 5 years after ITN: {results_intervention['prevalence'][-1]:.3f}")

    return results_baseline, results_intervention


def run_seasonal_example():
    """Run simulation with seasonal larval habitat."""
    print("\n" + "=" * 60)
    print("Seasonal Simulation")
    print("=" * 60)

    params = Parameters()

    # Set seasonal larval capacity (peak in rainy season months 6-9)
    monthly_capacity = [
        0.3, 0.3, 0.4, 0.5, 0.7, 0.9,  # Jan-Jun
        1.0, 1.0, 0.9, 0.6, 0.4, 0.3,  # Jul-Dec
    ]
    params.monthly_larval_capacity = monthly_capacity

    model = CompartmentalMalariaModel(params)
    model.initialize(initial_prevalence=0.2)

    # Run for 5 years
    results = model.run(duration_days=5 * 365, dt_output=7)  # Weekly output

    print(f"\nPrevalence range: {results['prevalence'].min():.3f} - {results['prevalence'].max():.3f}")
    print(f"EIR range: {results['eir'].min():.3f} - {results['eir'].max():.3f}")

    return results


def run_calibration_workflow():
    """Demonstrate calibration workflow."""
    print("\n" + "=" * 60)
    print("Calibration Workflow (simplified)")
    print("=" * 60)

    from .calibration import Calibrator, CALIBRATION_PARAMS

    # Show available calibration parameters
    print("\nCalibration parameters available:")
    for name, param in list(CALIBRATION_PARAMS.items())[:5]:
        print(f"  {name}: {param.description}")
        print(f"    Bounds: {param.bounds}, Affects: {param.affects}")

    print("\n(Full calibration requires EMOD target data)")
    print("See calibration.py for workflow details.")


def plot_results(results, title="Model Output"):
    """Plot key outputs."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(title)

    time_years = results["time"] / 365

    # Prevalence
    ax = axes[0, 0]
    ax.plot(time_years, results["prevalence"], "b-", label="Overall")
    ax.set_xlabel("Years")
    ax.set_ylabel("Prevalence")
    ax.set_title("Infection Prevalence")
    ax.legend()

    # Prevalence by age
    ax = axes[0, 1]
    age_labels = ["<5y", "5-15y", "15-50y", "50+"]
    for i, label in enumerate(age_labels):
        ax.plot(time_years, results["prevalence_by_age"][i], label=label)
    ax.set_xlabel("Years")
    ax.set_ylabel("Prevalence")
    ax.set_title("Prevalence by Age")
    ax.legend()

    # EIR
    ax = axes[1, 0]
    ax.plot(time_years, results["eir"] * 365, "r-")  # Convert to annual
    ax.set_xlabel("Years")
    ax.set_ylabel("Annual EIR")
    ax.set_title("Entomological Inoculation Rate")

    # Vector population
    ax = axes[1, 1]
    ax.plot(time_years, results["vector_total"], "g-", label="Total adults")
    ax.plot(time_years, results["vector_infectious"], "r-", label="Infectious")
    ax.set_xlabel("Years")
    ax.set_ylabel("Vector count")
    ax.set_title("Vector Population")
    ax.legend()

    plt.tight_layout()
    return fig


if __name__ == "__main__":
    # Run examples
    results1 = run_baseline_example()
    results2, results3 = run_intervention_example()
    results4 = run_seasonal_example()
    run_calibration_workflow()

    # Optionally plot (requires matplotlib)
    try:
        fig1 = plot_results(results1, "Baseline Simulation")
        fig2 = plot_results(results4, "Seasonal Simulation")
        plt.show()
    except ImportError:
        print("\nMatplotlib not available for plotting.")
