"""
Cohort-based visualization of immunity building.

Tracks a birth cohort as they age, showing how immunity accumulates
through repeated infections over their lifetime.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class CohortParams:
    """Parameters for cohort simulation."""
    # Immunity building (from infection)
    immunity_build_rate: float = 0.002  # per day while infected
    moi_immunity_mult: Tuple[float, float, float] = (1.0, 1.2, 1.4)

    # Immunity waning (when susceptible)
    immunity_wane_rate: float = 1.0 / (5 * 365)  # per day

    # Infection dynamics
    infection_duration: float = 180  # average days infected

    # Immunity effects
    immunity_protection: Tuple[float, float, float] = (0.0, 0.3, 0.6)


def simulate_cohort(
    n_individuals: int = 10000,
    max_age_years: int = 60,
    eir: float = 50.0,
    params: Optional[CohortParams] = None,
    dt: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate a birth cohort aging through time with infection and immunity dynamics.

    Each individual can be:
    - Susceptible with immunity level L/M/H
    - Infected with immunity level L/M/H

    Args:
        n_individuals: Size of birth cohort
        max_age_years: Maximum age to simulate
        eir: Annual entomological inoculation rate
        params: Cohort parameters
        dt: Time step in days

    Returns:
        ages: Array of ages in years
        immunity_dist: (n_times, 3) fraction in each immunity level
        infected_frac: (n_times,) fraction currently infected
        cumulative_infections: (n_times,) mean cumulative infections per person
    """
    if params is None:
        params = CohortParams()

    n_days = int(max_age_years * 365)
    n_steps = int(n_days / dt)
    output_interval = 30  # days

    # Daily infection probability from EIR
    # EIR = infectious bites per person per year
    daily_bite_rate = eir / 365.0

    # State for each individual
    # immunity_level: 0=Low, 1=Medium, 2=High
    immunity_level = np.zeros(n_individuals, dtype=int)

    # infected: True/False
    infected = np.zeros(n_individuals, dtype=bool)

    # Days since infection started (for duration tracking)
    days_infected = np.zeros(n_individuals)

    # Cumulative infection count
    cumulative_infections = np.zeros(n_individuals)

    # Output storage
    ages = []
    immunity_dists = []
    infected_fracs = []
    cumul_inf_means = []

    for step in range(n_steps):
        day = step * dt

        # Record output
        if step % output_interval == 0:
            ages.append(day / 365.0)

            # Immunity distribution
            imm_dist = np.zeros(3)
            for i in range(3):
                imm_dist[i] = np.mean(immunity_level == i)
            immunity_dists.append(imm_dist)

            infected_fracs.append(np.mean(infected))
            cumul_inf_means.append(np.mean(cumulative_infections))

        # --- Update dynamics ---

        # 1. New infections (susceptible -> infected)
        susceptible = ~infected
        if np.any(susceptible):
            # Protection based on immunity
            protection = np.array([params.immunity_protection[imm] for imm in immunity_level])
            infection_prob = daily_bite_rate * (1 - protection) * dt

            # Random infection events
            rand = np.random.random(n_individuals)
            new_infections = susceptible & (rand < infection_prob)

            infected[new_infections] = True
            days_infected[new_infections] = 0
            cumulative_infections[new_infections] += 1

        # 2. Recovery (infected -> susceptible)
        if np.any(infected):
            days_infected[infected] += dt
            recovery_prob = dt / params.infection_duration
            rand = np.random.random(n_individuals)
            recoveries = infected & (rand < recovery_prob)
            infected[recoveries] = False
            days_infected[recoveries] = 0

        # 3. Immunity building (while infected)
        if np.any(infected):
            for i in range(n_individuals):
                if infected[i] and immunity_level[i] < 2:
                    # Build rate depends on cumulative infections (proxy for MOI)
                    moi_idx = min(int(cumulative_infections[i]) - 1, 2)
                    moi_idx = max(0, moi_idx)
                    build_rate = params.immunity_build_rate * params.moi_immunity_mult[moi_idx]

                    if np.random.random() < build_rate * dt:
                        immunity_level[i] += 1

        # 4. Immunity waning (while susceptible)
        if np.any(susceptible):
            for i in range(n_individuals):
                if not infected[i] and immunity_level[i] > 0:
                    if np.random.random() < params.immunity_wane_rate * dt:
                        immunity_level[i] -= 1

    return (
        np.array(ages),
        np.array(immunity_dists),
        np.array(infected_fracs),
        np.array(cumul_inf_means),
    )


def simulate_cohort_fast(
    n_individuals: int = 10000,
    max_age_years: int = 60,
    eir: float = 50.0,
    params: Optional[CohortParams] = None,
    dt: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Faster vectorized version of cohort simulation.
    """
    if params is None:
        params = CohortParams()

    n_days = int(max_age_years * 365)
    n_steps = int(n_days / dt)
    output_interval = 30

    daily_bite_rate = eir / 365.0
    protection = np.array(params.immunity_protection)
    moi_mult = np.array(params.moi_immunity_mult)

    # State arrays
    immunity_level = np.zeros(n_individuals, dtype=int)
    infected = np.zeros(n_individuals, dtype=bool)
    cumulative_infections = np.zeros(n_individuals, dtype=int)

    # Output storage
    ages = []
    immunity_dists = []
    infected_fracs = []
    cumul_inf_means = []

    for step in range(n_steps):
        day = step * dt

        if step % output_interval == 0:
            ages.append(day / 365.0)
            imm_dist = np.array([np.mean(immunity_level == i) for i in range(3)])
            immunity_dists.append(imm_dist)
            infected_fracs.append(np.mean(infected))
            cumul_inf_means.append(np.mean(cumulative_infections))

        # New infections
        susceptible = ~infected
        if np.any(susceptible):
            sus_idx = np.where(susceptible)[0]
            inf_prob = daily_bite_rate * (1 - protection[immunity_level[sus_idx]]) * dt
            new_inf_mask = np.random.random(len(sus_idx)) < inf_prob
            new_inf_idx = sus_idx[new_inf_mask]
            infected[new_inf_idx] = True
            cumulative_infections[new_inf_idx] += 1

        # Recovery
        if np.any(infected):
            inf_idx = np.where(infected)[0]
            recovery_prob = dt / params.infection_duration
            rec_mask = np.random.random(len(inf_idx)) < recovery_prob
            infected[inf_idx[rec_mask]] = False

        # Immunity building (infected, not at max)
        can_build = infected & (immunity_level < 2)
        if np.any(can_build):
            build_idx = np.where(can_build)[0]
            moi_idx = np.clip(cumulative_infections[build_idx] - 1, 0, 2)
            build_rates = params.immunity_build_rate * moi_mult[moi_idx]
            build_mask = np.random.random(len(build_idx)) < build_rates * dt
            immunity_level[build_idx[build_mask]] += 1

        # Immunity waning (susceptible, not at min)
        can_wane = susceptible & (immunity_level > 0)
        if np.any(can_wane):
            wane_idx = np.where(can_wane)[0]
            wane_mask = np.random.random(len(wane_idx)) < params.immunity_wane_rate * dt
            immunity_level[wane_idx[wane_mask]] -= 1

    return (
        np.array(ages),
        np.array(immunity_dists),
        np.array(infected_fracs),
        np.array(cumul_inf_means),
    )


def plot_cohort_immunity(
    eirs: List[float] = [5, 20, 50, 100],
    max_age_years: int = 50,
    n_individuals: int = 5000,
    save_path: str = None,
):
    """
    Create cohort-based immunity visualization.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    colors = {'Low': '#e74c3c', 'Medium': '#f39c12', 'High': '#27ae60'}
    eir_colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(eirs)))

    # Plot 1: Mean immunity vs age for different EIRs
    ax1 = axes[0, 0]
    for eir, color in zip(eirs, eir_colors):
        print(f"  Simulating cohort for EIR={eir}...")
        ages, imm_dist, _, _ = simulate_cohort_fast(
            n_individuals=n_individuals,
            max_age_years=max_age_years,
            eir=eir,
        )
        mean_immunity = imm_dist[:, 0] * 0 + imm_dist[:, 1] * 1 + imm_dist[:, 2] * 2
        ax1.plot(ages, mean_immunity, label=f'EIR={eir}', color=color, linewidth=2)

    ax1.set_xlabel('Age (years)', fontsize=11)
    ax1.set_ylabel('Mean Immunity Level', fontsize=11)
    ax1.set_title('Cohort Immunity Acquisition Over Lifetime', fontsize=12)
    ax1.legend(title='Annual EIR')
    ax1.set_ylim(0, 2.1)
    ax1.set_yticks([0, 1, 2])
    ax1.set_yticklabels(['Low', 'Medium', 'High'])
    ax1.grid(True, alpha=0.3)

    # Plot 2: Stacked area - immunity distribution over age (EIR=50)
    ax2 = axes[0, 1]
    ages, imm_dist, _, _ = simulate_cohort_fast(
        n_individuals=n_individuals,
        max_age_years=max_age_years,
        eir=50,
    )

    ax2.fill_between(ages, 0, imm_dist[:, 0],
                     label='Low', color=colors['Low'], alpha=0.8)
    ax2.fill_between(ages, imm_dist[:, 0], imm_dist[:, 0] + imm_dist[:, 1],
                     label='Medium', color=colors['Medium'], alpha=0.8)
    ax2.fill_between(ages, imm_dist[:, 0] + imm_dist[:, 1], 1,
                     label='High', color=colors['High'], alpha=0.8)

    ax2.set_xlabel('Age (years)', fontsize=11)
    ax2.set_ylabel('Fraction of Cohort', fontsize=11)
    ax2.set_title('Immunity Distribution as Cohort Ages\n(EIR=50)', fontsize=12)
    ax2.legend(loc='right')
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3)

    # Plot 3: Cumulative infections vs age
    ax3 = axes[1, 0]
    for eir, color in zip(eirs, eir_colors):
        ages, _, _, cumul_inf = simulate_cohort_fast(
            n_individuals=n_individuals,
            max_age_years=max_age_years,
            eir=eir,
        )
        ax3.plot(ages, cumul_inf, label=f'EIR={eir}', color=color, linewidth=2)

    ax3.set_xlabel('Age (years)', fontsize=11)
    ax3.set_ylabel('Mean Cumulative Infections', fontsize=11)
    ax3.set_title('Lifetime Infection Burden', fontsize=12)
    ax3.legend(title='Annual EIR')
    ax3.grid(True, alpha=0.3)

    # Plot 4: Effect of immunity build rate
    ax4 = axes[1, 1]
    build_rates = [0.001, 0.002, 0.005, 0.01]
    for rate in build_rates:
        params = CohortParams(immunity_build_rate=rate)
        ages, imm_dist, _, _ = simulate_cohort_fast(
            n_individuals=n_individuals,
            max_age_years=max_age_years,
            eir=50,
            params=params,
        )
        mean_immunity = imm_dist[:, 0] * 0 + imm_dist[:, 1] * 1 + imm_dist[:, 2] * 2
        ax4.plot(ages, mean_immunity, label=f'rate={rate}', linewidth=2)

    ax4.set_xlabel('Age (years)', fontsize=11)
    ax4.set_ylabel('Mean Immunity Level', fontsize=11)
    ax4.set_title('Effect of Immunity Build Rate on Cohort\n(EIR=50)', fontsize=12)
    ax4.legend()
    ax4.set_ylim(0, 2.1)
    ax4.set_yticks([0, 1, 2])
    ax4.set_yticklabels(['Low', 'Medium', 'High'])
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")

    plt.show()
    return fig


def plot_cohort_detail(
    eir: float = 50,
    max_age_years: int = 50,
    n_individuals: int = 5000,
    save_path: str = None,
):
    """
    Detailed single-EIR cohort visualization.
    """
    print(f"Simulating cohort for EIR={eir}...")
    ages, imm_dist, infected_frac, cumul_inf = simulate_cohort_fast(
        n_individuals=n_individuals,
        max_age_years=max_age_years,
        eir=eir,
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    colors = {'Low': '#e74c3c', 'Medium': '#f39c12', 'High': '#27ae60'}

    # Plot 1: Immunity distribution stacked area
    ax1 = axes[0, 0]
    ax1.fill_between(ages, 0, imm_dist[:, 0],
                     label='Low Immunity', color=colors['Low'], alpha=0.8)
    ax1.fill_between(ages, imm_dist[:, 0], imm_dist[:, 0] + imm_dist[:, 1],
                     label='Medium Immunity', color=colors['Medium'], alpha=0.8)
    ax1.fill_between(ages, imm_dist[:, 0] + imm_dist[:, 1], 1,
                     label='High Immunity', color=colors['High'], alpha=0.8)
    ax1.set_xlabel('Age (years)')
    ax1.set_ylabel('Fraction of Cohort')
    ax1.set_title(f'Immunity Distribution Over Lifetime\n(Birth Cohort, EIR={eir})')
    ax1.legend(loc='center right')
    ax1.set_ylim(0, 1)

    # Plot 2: Individual immunity levels over time
    ax2 = axes[0, 1]
    ax2.plot(ages, imm_dist[:, 0], label='Low', color=colors['Low'], linewidth=2)
    ax2.plot(ages, imm_dist[:, 1], label='Medium', color=colors['Medium'], linewidth=2)
    ax2.plot(ages, imm_dist[:, 2], label='High', color=colors['High'], linewidth=2)
    ax2.set_xlabel('Age (years)')
    ax2.set_ylabel('Fraction of Cohort')
    ax2.set_title('Immunity Level Fractions Over Time')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Infection prevalence and cumulative infections
    ax3 = axes[1, 0]
    ax3.plot(ages, infected_frac * 100, 'b-', linewidth=2, label='Currently infected')
    ax3.set_xlabel('Age (years)')
    ax3.set_ylabel('Percent Infected', color='b')
    ax3.tick_params(axis='y', labelcolor='b')
    ax3.set_ylim(0, max(infected_frac * 100) * 1.2)

    ax3b = ax3.twinx()
    ax3b.plot(ages, cumul_inf, 'r--', linewidth=2, label='Cumulative infections')
    ax3b.set_ylabel('Cumulative Infections', color='r')
    ax3b.tick_params(axis='y', labelcolor='r')

    ax3.set_title('Infection Dynamics Over Lifetime')
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3b.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, loc='center right')

    # Plot 4: Mean immunity with annotations
    ax4 = axes[1, 1]
    mean_immunity = imm_dist[:, 0] * 0 + imm_dist[:, 1] * 1 + imm_dist[:, 2] * 2
    ax4.plot(ages, mean_immunity, 'k-', linewidth=3)
    ax4.fill_between(ages, 0, mean_immunity, alpha=0.3, color='green')

    ax4.set_xlabel('Age (years)')
    ax4.set_ylabel('Mean Immunity Level')
    ax4.set_title('Mean Immunity Acquisition')
    ax4.set_ylim(0, 2.1)
    ax4.set_yticks([0, 1, 2])
    ax4.set_yticklabels(['Low', 'Medium', 'High'])
    ax4.grid(True, alpha=0.3)

    # Add milestone annotations
    for target_imm, label in [(0.5, '25% medium'), (1.0, '50% medium'), (1.5, '50% high')]:
        idx = np.where(mean_immunity >= target_imm)[0]
        if len(idx) > 0:
            age_at_target = ages[idx[0]]
            ax4.axhline(y=target_imm, color='gray', linestyle=':', alpha=0.5)
            ax4.annotate(f'{label}\nat age {age_at_target:.1f}',
                        xy=(age_at_target, target_imm),
                        xytext=(age_at_target + 5, target_imm + 0.15),
                        fontsize=9,
                        arrowprops=dict(arrowstyle='->', color='gray', alpha=0.7))

    plt.suptitle(f'Birth Cohort Immunity Dynamics (EIR = {eir} infectious bites/person/year)',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")

    plt.show()
    return fig


if __name__ == "__main__":
    print("Generating cohort-based immunity visualizations...")
    print("This simulates individual-level dynamics.\n")

    # Multi-EIR comparison
    plot_cohort_immunity(
        eirs=[5, 20, 50, 100],
        max_age_years=50,
        n_individuals=5000,
        save_path="cohort_immunity_comparison.png"
    )

    # Detailed single-EIR view
    plot_cohort_detail(
        eir=50,
        max_age_years=50,
        n_individuals=5000,
        save_path="cohort_immunity_detail.png"
    )
