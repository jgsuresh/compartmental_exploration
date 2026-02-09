"""
Baseline transmission scenarios at different intensity levels.

Run with:
    python -m compartmental_exploration.examples.baseline_transmission
"""

import sys
import os
import numpy as np
import matplotlib
# Use non-interactive backend if no display
if os.environ.get('DISPLAY') is None and sys.platform != 'win32':
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from compartmental_exploration.model import CompartmentalMalariaModel
from compartmental_exploration.parameters import Parameters


def run_baseline_scenarios():
    """Run model at different transmission intensities."""

    # Different larval capacities -> different EIR levels
    larval_capacities = [5000, 10000, 20000, 40000, 80000]
    labels = ["Very Low", "Low", "Moderate", "High", "Very High"]
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(larval_capacities)))

    results_all = []

    print("Running baseline scenarios...")
    for cap, label in zip(larval_capacities, labels):
        print(f"  {label} transmission (K={cap})...")

        params = Parameters()
        params.base_larval_capacity = cap

        model = CompartmentalMalariaModel(params)
        model.initialize(initial_prevalence=0.1)
        results = model.run(duration_days=20*365, dt_output=30)

        results_all.append({
            "label": label,
            "capacity": cap,
            "results": results,
            "final_prev": results["prevalence"][-1],
            "final_eir": results["eir"][-1] * 365,
        })

    return results_all, colors


def plot_results(results_all, colors):
    """Plot comparison of transmission scenarios."""

    fig = plt.figure(figsize=(16, 16))
    gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3)
    fig.suptitle("Baseline Transmission Scenarios", fontsize=14, fontweight="bold", y=0.98)

    age_labels = ["<5y", "5-15y", "15-50y", "50+"]

    # Row 1: Time series
    # Plot 1: Prevalence (true + detected) over time
    ax = fig.add_subplot(gs[0, 0])
    for res, color in zip(results_all, colors):
        time_yrs = res["results"]["time"] / 365
        ax.plot(time_yrs, res["results"]["prevalence"],
                color=color, label=res["label"], linewidth=2)
        ax.plot(time_yrs, res["results"]["detected_prevalence"],
                color=color, linestyle="--", linewidth=1.5, alpha=0.7)
    ax.set_xlabel("Years")
    ax.set_ylabel("Prevalence")
    ax.set_title("Prevalence (solid=true, dashed=RDT+)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    # Plot 2: EIR over time
    ax = fig.add_subplot(gs[0, 1])
    for res, color in zip(results_all, colors):
        time_yrs = res["results"]["time"] / 365
        ax.plot(time_yrs, res["results"]["eir"] * 365,
                color=color, label=res["label"], linewidth=2)
    ax.set_xlabel("Years")
    ax.set_ylabel("Annual EIR")
    ax.set_title("Entomological Inoculation Rate")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Plot 3: Clinical incidence over time
    ax = fig.add_subplot(gs[0, 2])
    for res, color in zip(results_all, colors):
        time_yrs = res["results"]["time"] / 365
        ax.plot(time_yrs, res["results"]["clinical_incidence"],
                color=color, label=res["label"], linewidth=2)
    ax.set_xlabel("Years")
    ax.set_ylabel("Cases per 1000/yr")
    ax.set_title("Clinical Incidence")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Row 2: Age-stratified metrics over time (for highest transmission)
    high_res = results_all[-1]["results"]  # Highest transmission
    time_yrs = high_res["time"] / 365
    age_colors = ["red", "orange", "blue", "purple"]

    # Plot 4: Prevalence by age over time
    ax = fig.add_subplot(gs[1, 0])
    for a, (label, color) in enumerate(zip(age_labels, age_colors)):
        ax.plot(time_yrs, high_res["prevalence_by_age"][a, :],
                color=color, label=label, linewidth=2)
    ax.set_xlabel("Years")
    ax.set_ylabel("Prevalence")
    ax.set_title("True Prevalence by Age (High Transmission)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    # Plot 5: Detected prevalence by age over time
    ax = fig.add_subplot(gs[1, 1])
    for a, (label, color) in enumerate(zip(age_labels, age_colors)):
        ax.plot(time_yrs, high_res["detected_prevalence_by_age"][a, :],
                color=color, label=label, linewidth=2)
    ax.set_xlabel("Years")
    ax.set_ylabel("Detected Prevalence")
    ax.set_title("RDT+ Prevalence by Age (High Transmission)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    # Plot 6: Clinical incidence by age over time
    ax = fig.add_subplot(gs[1, 2])
    for a, (label, color) in enumerate(zip(age_labels, age_colors)):
        ax.plot(time_yrs, high_res["clinical_incidence_by_age"][a, :],
                color=color, label=label, linewidth=2)
    ax.set_xlabel("Years")
    ax.set_ylabel("Cases per 1000/yr")
    ax.set_title("Clinical Incidence by Age (High Transmission)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Row 3: Population and vector dynamics
    # Plot 7: Human population over time
    ax = fig.add_subplot(gs[2, 0])
    for res, color in zip(results_all, colors):
        time_yrs = res["results"]["time"] / 365
        ax.plot(time_yrs, res["results"]["population"],
                color=color, label=res["label"], linewidth=2)
    ax.set_xlabel("Years")
    ax.set_ylabel("Population")
    ax.set_title("Human Population")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Plot 8: Vector populations over time (total and infectious)
    ax = fig.add_subplot(gs[2, 1])
    for res, color in zip(results_all, colors):
        time_yrs = res["results"]["time"] / 365
        ax.plot(time_yrs, res["results"]["vector_total"],
                color=color, label=res["label"], linewidth=2)
        ax.plot(time_yrs, res["results"]["vector_infectious"],
                color=color, linestyle="--", linewidth=1.5, alpha=0.7)
    ax.set_xlabel("Years")
    ax.set_ylabel("Vectors")
    ax.set_title("Vector Population (solid=total, dashed=infectious)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Plot 9: Bites per day
    ax = fig.add_subplot(gs[2, 2])
    for res, color in zip(results_all, colors):
        time_yrs = res["results"]["time"] / 365
        ax.plot(time_yrs, res["results"]["bites_per_day"],
                color=color, label=res["label"], linewidth=2)
        ax.plot(time_yrs, res["results"]["infectious_bites_per_day"],
                color=color, linestyle="--", linewidth=1.5, alpha=0.7)
    ax.set_xlabel("Years")
    ax.set_ylabel("Bites per Person per Day")
    ax.set_title("Bites per Person per Day (solid=total, dashed=infectious)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Row 4: Summary bar charts at equilibrium
    x = np.arange(len(age_labels))
    width = 0.15

    # Plot 10: Prevalence by age at equilibrium
    ax = fig.add_subplot(gs[3, 0])
    for i, (res, color) in enumerate(zip(results_all, colors)):
        prev_by_age = res["results"]["prevalence_by_age"][:, -1]
        ax.bar(x + i*width, prev_by_age, width, label=res["label"], color=color)
    ax.set_xlabel("Age Group")
    ax.set_ylabel("Prevalence")
    ax.set_title("True Prevalence by Age (Year 20)")
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(age_labels)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 11: Detected prevalence by age at equilibrium
    ax = fig.add_subplot(gs[3, 1])
    for i, (res, color) in enumerate(zip(results_all, colors)):
        det_prev_by_age = res["results"]["detected_prevalence_by_age"][:, -1]
        ax.bar(x + i*width, det_prev_by_age, width, label=res["label"], color=color)
    ax.set_xlabel("Age Group")
    ax.set_ylabel("Detected Prevalence")
    ax.set_title("RDT+ Prevalence by Age (Year 20)")
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(age_labels)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 12: Clinical incidence by age at equilibrium
    ax = fig.add_subplot(gs[3, 2])
    for i, (res, color) in enumerate(zip(results_all, colors)):
        inc_by_age = res["results"]["clinical_incidence_by_age"][:, -1]
        ax.bar(x + i*width, inc_by_age, width, label=res["label"], color=color)
    ax.set_xlabel("Age Group")
    ax.set_ylabel("Cases per 1000/yr")
    ax.set_title("Clinical Incidence by Age (Year 20)")
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(age_labels)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    return fig


def print_summary(results_all):
    """Print summary table."""
    print("\n" + "="*80)
    print("SUMMARY: Equilibrium Values (Year 20)")
    print("="*80)
    print(f"{'Scenario':<12} {'EIR/yr':>8} {'True Prev':>10} {'RDT+ Prev':>10} {'Clin Inc':>10} {'Vectors':>10}")
    print("-"*80)
    for res in results_all:
        final_det_prev = res["results"]["detected_prevalence"][-1]
        final_clin_inc = res["results"]["clinical_incidence"][-1]
        final_vectors = res["results"]["vector_total"][-1]
        print(f"{res['label']:<12} {res['final_eir']:>8.1f} {res['final_prev']:>10.3f} "
              f"{final_det_prev:>10.3f} {final_clin_inc:>10.0f} {final_vectors:>10.0f}")
    print("="*80)

    # Age breakdown for highest transmission
    high_res = results_all[-1]
    print(f"\nAge breakdown for {high_res['label']} transmission:")
    print("-"*60)
    age_labels = ["<5y", "5-15y", "15-50y", "50+"]
    print(f"{'Age':<10} {'True Prev':>12} {'RDT+ Prev':>12} {'Clin Inc':>12}")
    print("-"*60)
    for a, label in enumerate(age_labels):
        prev = high_res["results"]["prevalence_by_age"][a, -1]
        det_prev = high_res["results"]["detected_prevalence_by_age"][a, -1]
        clin_inc = high_res["results"]["clinical_incidence_by_age"][a, -1]
        print(f"{label:<10} {prev:>12.3f} {det_prev:>12.3f} {clin_inc:>12.0f}")
    print("="*60)


if __name__ == "__main__":
    results_all, colors = run_baseline_scenarios()
    print_summary(results_all)

    fig = plot_results(results_all, colors)

    # Save figure
    output_path = Path(__file__).parent / "baseline_transmission.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nFigure saved to: {output_path}")

    # plt.show()  # Comment out for non-interactive runs
