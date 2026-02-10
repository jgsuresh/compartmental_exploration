"""
Seasonal transmission patterns with different seasonality profiles.

Run with:
    python -m compartmental_exploration.examples.seasonal_transmission
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from compartmental_exploration.model_jax import CompartmentalMalariaModelJAX
from compartmental_exploration.parameters import Parameters
from compartmental_exploration.emod_interface import SEASONALITY_PROFILES


def run_seasonal_scenarios():
    """Run model with different seasonality profiles."""

    profiles_to_test = ["constant", "single_peak", "double_peak", "sahel", "perennial"]

    results_all = []

    # Note: The JAX backend uses constant K_L (no time-varying seasonality).
    # We run each profile at an EIR scaled by the average of its monthly values,
    # so that profiles with lower average capacity get lower EIR.
    base_eir = 10.0

    print("Running seasonal scenarios...")
    for profile_name in profiles_to_test:
        print(f"  {profile_name}...")

        profile = SEASONALITY_PROFILES[profile_name]
        avg_season = np.mean(profile.monthly_values)
        target_eir = base_eir * avg_season

        params = Parameters()
        model = CompartmentalMalariaModelJAX(params)
        model.initialize(initial_prevalence=0.1, target_eir=target_eir)

        # Run for 10 years, output weekly for seasonal resolution
        results = model.run(duration_days=10*365, dt_output=7)

        # Extract last 2 years for plotting seasonal pattern
        last_2yr_mask = results["time"] >= 8*365
        time_last2yr = results["time"][last_2yr_mask] - 8*365  # Reset to 0

        results_all.append({
            "name": profile_name,
            "monthly_values": profile.monthly_values,
            "results": results,
            "time_last2yr": time_last2yr,
            "prev_last2yr": results["prevalence"][last_2yr_mask],
            "eir_last2yr": results["eir"][last_2yr_mask],
            "mean_prev": np.mean(results["prevalence"][last_2yr_mask]),
            "mean_eir": np.mean(results["eir"][last_2yr_mask]) * 365,
        })

    return results_all


def plot_results(results_all):
    """Plot seasonal transmission patterns."""

    colors = ["gray", "blue", "purple", "orange", "green"]

    fig = plt.figure(figsize=(14, 10))

    # Create grid for subplots
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)

    # Plot 1: Monthly habitat profiles (top left)
    ax1 = fig.add_subplot(gs[0, 0])
    months = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
    for res, color in zip(results_all, colors):
        ax1.plot(range(12), res["monthly_values"], "o-", color=color,
                label=res["name"], linewidth=2, markersize=5)
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Relative Capacity")
    ax1.set_title("Larval Habitat Seasonality")
    ax1.set_xticks(range(12))
    ax1.set_xticklabels(months)
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Prevalence time series (full) (top middle + right)
    ax2 = fig.add_subplot(gs[0, 1:])
    for res, color in zip(results_all, colors):
        time_yrs = res["results"]["time"] / 365
        ax2.plot(time_yrs, res["results"]["prevalence"], color=color,
                label=res["name"], linewidth=1.5, alpha=0.8)
    ax2.set_xlabel("Years")
    ax2.set_ylabel("Prevalence")
    ax2.set_title("Prevalence Over 10 Years")
    ax2.legend(loc="lower right", fontsize=8)
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3)

    # Plot 3: Seasonal prevalence (last 2 years) (middle left + center)
    ax3 = fig.add_subplot(gs[1, :2])
    for res, color in zip(results_all, colors):
        time_days = res["time_last2yr"]
        ax3.plot(time_days, res["prev_last2yr"], color=color,
                label=res["name"], linewidth=2)
    ax3.set_xlabel("Days (Years 8-10)")
    ax3.set_ylabel("Prevalence")
    ax3.set_title("Seasonal Prevalence Pattern (Last 2 Years)")
    ax3.legend(loc="upper right", fontsize=8)
    ax3.set_ylim(0, 1)
    ax3.grid(True, alpha=0.3)

    # Add year markers
    for yr in [365, 730]:
        ax3.axvline(yr, color="gray", linestyle=":", alpha=0.5)

    # Plot 4: Seasonal EIR (last 2 years) (middle right)
    ax4 = fig.add_subplot(gs[1, 2])
    for res, color in zip(results_all, colors):
        time_days = res["time_last2yr"]
        ax4.plot(time_days, res["eir_last2yr"] * 365, color=color,
                label=res["name"], linewidth=2)
    ax4.set_xlabel("Days")
    ax4.set_ylabel("Annual EIR (instantaneous)")
    ax4.set_title("Seasonal EIR Pattern")
    ax4.grid(True, alpha=0.3)

    # Plot 5: Mean prevalence comparison (bottom left)
    ax5 = fig.add_subplot(gs[2, 0])
    names = [res["name"] for res in results_all]
    mean_prevs = [res["mean_prev"] for res in results_all]
    bars = ax5.bar(range(len(names)), mean_prevs, color=colors)
    ax5.set_xlabel("Seasonality Profile")
    ax5.set_ylabel("Mean Prevalence")
    ax5.set_title("Mean Prevalence (Years 8-10)")
    ax5.set_xticks(range(len(names)))
    ax5.set_xticklabels(names, rotation=30, ha="right")
    ax5.set_ylim(0, 1)
    ax5.grid(True, alpha=0.3, axis="y")

    # Plot 6: Mean EIR comparison (bottom center)
    ax6 = fig.add_subplot(gs[2, 1])
    mean_eirs = [res["mean_eir"] for res in results_all]
    bars = ax6.bar(range(len(names)), mean_eirs, color=colors)
    ax6.set_xlabel("Seasonality Profile")
    ax6.set_ylabel("Mean Annual EIR")
    ax6.set_title("Mean EIR (Years 8-10)")
    ax6.set_xticks(range(len(names)))
    ax6.set_xticklabels(names, rotation=30, ha="right")
    ax6.grid(True, alpha=0.3, axis="y")

    # Plot 7: Seasonal amplitude (bottom right)
    ax7 = fig.add_subplot(gs[2, 2])
    amplitudes = []
    for res in results_all:
        prev_min = np.min(res["prev_last2yr"])
        prev_max = np.max(res["prev_last2yr"])
        amplitude = (prev_max - prev_min) / res["mean_prev"] if res["mean_prev"] > 0 else 0
        amplitudes.append(amplitude * 100)

    bars = ax7.bar(range(len(names)), amplitudes, color=colors)
    ax7.set_xlabel("Seasonality Profile")
    ax7.set_ylabel("Amplitude (% of mean)")
    ax7.set_title("Seasonal Amplitude")
    ax7.set_xticks(range(len(names)))
    ax7.set_xticklabels(names, rotation=30, ha="right")
    ax7.grid(True, alpha=0.3, axis="y")

    fig.suptitle("Seasonal Transmission Dynamics", fontsize=14, fontweight="bold", y=1.02)

    return fig


def print_summary(results_all):
    """Print summary table."""
    print("\n" + "="*70)
    print("SUMMARY: Seasonal Patterns (Years 8-10)")
    print("="*70)
    print(f"{'Profile':<15} {'Mean Prev':>12} {'Min Prev':>12} {'Max Prev':>12} {'Mean EIR':>12}")
    print("-"*70)
    for res in results_all:
        prev_min = np.min(res["prev_last2yr"])
        prev_max = np.max(res["prev_last2yr"])
        print(f"{res['name']:<15} {res['mean_prev']:>12.3f} {prev_min:>12.3f} {prev_max:>12.3f} {res['mean_eir']:>12.1f}")
    print("="*70)


if __name__ == "__main__":
    results_all = run_seasonal_scenarios()
    print_summary(results_all)

    fig = plot_results(results_all)

    output_path = Path(__file__).parent / "seasonal_transmission.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nFigure saved to: {output_path}")

    plt.show()
