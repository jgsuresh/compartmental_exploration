"""
Compare effects of different interventions: ITN, IRS, and combined.

Run with:
    python -m compartmental_exploration.examples.intervention_comparison
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from compartmental_exploration.model_jax import CompartmentalMalariaModelJAX
from compartmental_exploration.parameters import Parameters
from compartmental_exploration.interventions import ITN, IRS


def run_intervention_scenarios():
    """Run model with different intervention strategies."""

    # Base parameters (moderate-high transmission, EIR=10)
    base_params = Parameters()
    base_target_eir = 10.0

    # Burn-in period before intervention
    burnin_years = 5
    post_years = 10
    intervention_day = burnin_years * 365

    scenarios = [
        {
            "name": "No Intervention",
            "interventions": [],
        },
        {
            "name": "ITN 60%",
            "interventions": [
                ("ITN", ITN(deploy_day=intervention_day, coverage=0.6, usage=0.8,
                           initial_blocking=0.6, initial_killing=0.3))
            ],
        },
        {
            "name": "ITN 80%",
            "interventions": [
                ("ITN", ITN(deploy_day=intervention_day, coverage=0.8, usage=0.8,
                           initial_blocking=0.6, initial_killing=0.3))
            ],
        },
        {
            "name": "IRS 60%",
            "interventions": [
                ("IRS", IRS(deploy_day=intervention_day, coverage=0.6,
                           initial_killing=0.5))
            ],
        },
        {
            "name": "ITN 60% + IRS 60%",
            "interventions": [
                ("ITN", ITN(deploy_day=intervention_day, coverage=0.6, usage=0.8,
                           initial_blocking=0.6, initial_killing=0.3)),
                ("IRS", IRS(deploy_day=intervention_day, coverage=0.6,
                           initial_killing=0.5))
            ],
        },
    ]

    results_all = []

    print("Running intervention scenarios...")
    for scenario in scenarios:
        print(f"  {scenario['name']}...")

        model = CompartmentalMalariaModelJAX(Parameters(**base_params.to_dict()))
        model.initialize(initial_prevalence=0.1, target_eir=base_target_eir)

        # Burn-in
        results_burnin = model.run(duration_days=burnin_years * 365, dt_output=30)

        # Add interventions
        for name, interv in scenario["interventions"]:
            model.add_intervention(name, interv)

        # Post-intervention
        results_post = model.run(duration_days=post_years * 365, dt_output=30)

        # Combine results
        combined_time = np.concatenate([results_burnin["time"], results_post["time"]])
        combined_prev = np.concatenate([results_burnin["prevalence"], results_post["prevalence"]])
        combined_eir = np.concatenate([results_burnin["eir"], results_post["eir"]])

        # Get baseline prevalence (just before intervention)
        baseline_prev = results_burnin["prevalence"][-1]
        final_prev = results_post["prevalence"][-1]

        results_all.append({
            "name": scenario["name"],
            "time": combined_time,
            "prevalence": combined_prev,
            "eir": combined_eir,
            "baseline_prev": baseline_prev,
            "final_prev": final_prev,
            "reduction": (baseline_prev - final_prev) / baseline_prev if baseline_prev > 0 else 0,
        })

    return results_all, intervention_day


def plot_results(results_all, intervention_day):
    """Plot intervention comparison."""

    colors = ["gray", "blue", "darkblue", "orange", "green"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Intervention Comparison", fontsize=14, fontweight="bold")

    # Plot 1: Prevalence over time
    ax = axes[0, 0]
    for res, color in zip(results_all, colors):
        time_yrs = res["time"] / 365
        ax.plot(time_yrs, res["prevalence"], color=color, label=res["name"], linewidth=2)

    ax.axvline(intervention_day / 365, color="red", linestyle="--", alpha=0.5,
               label="Intervention Start")
    ax.set_xlabel("Years")
    ax.set_ylabel("Prevalence")
    ax.set_title("Prevalence Over Time")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    # Plot 2: EIR over time
    ax = axes[0, 1]
    for res, color in zip(results_all, colors):
        time_yrs = res["time"] / 365
        ax.plot(time_yrs, res["eir"] * 365, color=color, label=res["name"], linewidth=2)

    ax.axvline(intervention_day / 365, color="red", linestyle="--", alpha=0.5)
    ax.set_xlabel("Years")
    ax.set_ylabel("Annual EIR")
    ax.set_title("EIR Over Time")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Plot 3: Prevalence reduction bar chart
    ax = axes[1, 0]
    names = [res["name"] for res in results_all[1:]]  # Skip "No Intervention"
    reductions = [res["reduction"] * 100 for res in results_all[1:]]

    bars = ax.bar(range(len(names)), reductions, color=colors[1:])
    ax.set_xlabel("Intervention")
    ax.set_ylabel("Prevalence Reduction (%)")
    ax.set_title("Prevalence Reduction vs No Intervention")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3, axis="y")

    # Add value labels on bars
    for bar, val in zip(bars, reductions):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{val:.0f}%", ha="center", va="bottom", fontsize=9)

    # Plot 4: Final prevalence comparison
    ax = axes[1, 1]
    names = [res["name"] for res in results_all]
    final_prevs = [res["final_prev"] for res in results_all]

    bars = ax.barh(range(len(names)), final_prevs, color=colors)
    ax.set_xlabel("Final Prevalence")
    ax.set_ylabel("Scenario")
    ax.set_title("Final Prevalence (Year 15)")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlim(0, 1)
    ax.grid(True, alpha=0.3, axis="x")

    # Add value labels
    for bar, val in zip(bars, final_prevs):
        ax.text(val + 0.02, bar.get_y() + bar.get_height()/2,
                f"{val:.2f}", va="center", fontsize=9)

    plt.tight_layout()
    return fig


def print_summary(results_all):
    """Print summary table."""
    print("\n" + "="*70)
    print("SUMMARY: Intervention Effects")
    print("="*70)
    print(f"{'Scenario':<25} {'Baseline':>12} {'Final':>12} {'Reduction':>12}")
    print("-"*70)
    for res in results_all:
        print(f"{res['name']:<25} {res['baseline_prev']:>12.3f} {res['final_prev']:>12.3f} {res['reduction']*100:>11.1f}%")
    print("="*70)


if __name__ == "__main__":
    results_all, intervention_day = run_intervention_scenarios()
    print_summary(results_all)

    fig = plot_results(results_all, intervention_day)

    output_path = Path(__file__).parent / "intervention_comparison.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nFigure saved to: {output_path}")

    plt.show()
