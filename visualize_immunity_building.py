"""
Visualization of immunity building dynamics under different EIR conditions.

Shows how a cohort's immunity distribution evolves over time as individuals
get infected and build immunity (Low -> Medium -> High).
"""

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple

from .parameters import Parameters
from .model_jax import params_to_jax
from .core_jax import N_AGES, N_IMMUNITY, N_MOI, N_TOTAL
from .dynamics_jax_vectorized import compute_derivatives_vectorized


def run_with_trajectory(
    jax_params,
    years: int = 20,
    dt: float = 1.0,
    population: float = 10000.0,
    initial_prevalence: float = 0.01,
    output_interval_days: int = 30,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run model and return trajectory of immunity distribution over time.

    Returns:
        times: Array of time points in years
        immunity_dist: Array of shape (n_times, n_ages, n_immunity) with fraction in each immunity level
    """
    # Initialize with mostly low immunity
    y = jnp.zeros(N_TOTAL)

    age_dist = jnp.array([0.15, 0.25, 0.45, 0.15])

    for a in range(N_AGES):
        pop_a = population * age_dist[a]
        # Start everyone in low immunity
        s_pop = pop_a * (1 - initial_prevalence)
        inf_pop = pop_a * initial_prevalence

        # Susceptible: all in low immunity
        y = y.at[a * N_IMMUNITY + 0].set(s_pop)  # Low immunity susceptible

        # Infected: distribute across MOI, all in low immunity
        for m in range(N_MOI):
            moi_frac = [0.7, 0.2, 0.1][m]
            ie_idx = 12 + a * (N_IMMUNITY * N_MOI) + 0 * N_MOI + m  # immunity=0 (Low)
            il_idx = 48 + a * (N_IMMUNITY * N_MOI) + 0 * N_MOI + m
            y = y.at[ie_idx].set(inf_pop * 0.6 * moi_frac)
            y = y.at[il_idx].set(inf_pop * 0.4 * moi_frac)

    # Initialize vectors
    target_vector_ratio = 2.0
    total_vectors = population * target_vector_ratio
    y = y.at[84].set(total_vectors * 0.3)  # V_L
    y = y.at[85].set(total_vectors * 0.5)  # V_S
    y = y.at[86].set(total_vectors * 0.1 * initial_prevalence)  # V_E
    y = y.at[87].set(total_vectors * 0.1 * initial_prevalence)  # V_I

    # Run simulation
    n_steps = int(years * 365 / dt)
    n_outputs = n_steps // output_interval_days + 1

    times = []
    immunity_dists = []

    for step in range(n_steps):
        if step % output_interval_days == 0:
            # Extract immunity distribution
            S = y[:12].reshape(N_AGES, N_IMMUNITY)
            I_E = y[12:48].reshape(N_AGES, N_IMMUNITY, N_MOI)
            I_L = y[48:84].reshape(N_AGES, N_IMMUNITY, N_MOI)

            # Total in each immunity level per age
            pop_by_imm = S + I_E.sum(axis=2) + I_L.sum(axis=2)  # (N_AGES, N_IMMUNITY)
            pop_by_age = pop_by_imm.sum(axis=1, keepdims=True)

            # Fraction in each immunity level
            imm_frac = pop_by_imm / (pop_by_age + 1e-8)

            times.append(step * dt / 365)
            immunity_dists.append(np.array(imm_frac))

        # Euler step
        dy = compute_derivatives_vectorized(y, 0.0, jax_params)
        y = jnp.maximum(y + dt * dy, 0.0)

    return np.array(times), np.array(immunity_dists)


def compute_mean_immunity(immunity_dist: np.ndarray) -> np.ndarray:
    """
    Compute mean immunity level (0=Low, 1=Medium, 2=High) over time.

    Args:
        immunity_dist: Shape (n_times, n_ages, n_immunity)

    Returns:
        mean_immunity: Shape (n_times, n_ages)
    """
    weights = np.array([0, 1, 2])  # L=0, M=1, H=2
    return (immunity_dist * weights[None, None, :]).sum(axis=2)


def plot_immunity_building(
    eirs: List[float] = [5, 20, 50, 100],
    years: int = 20,
    save_path: str = None,
):
    """
    Create visualization of immunity building under different EIR conditions.
    """
    params = Parameters()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    age_labels = ['<5 years', '5-15 years', '15-50 years', '50+ years']
    immunity_labels = ['Low', 'Medium', 'High']
    colors = ['#e74c3c', '#f39c12', '#27ae60']  # Red, Orange, Green

    # Plot 1: Mean immunity over time for different EIRs (all ages combined)
    ax1 = axes[0, 0]
    for eir in eirs:
        jax_params = params_to_jax(params, target_eir=eir)
        times, imm_dist = run_with_trajectory(jax_params, years=years)

        # Average across ages (weighted by population)
        age_weights = np.array([0.15, 0.25, 0.45, 0.15])
        mean_imm = compute_mean_immunity(imm_dist)
        overall_mean = (mean_imm * age_weights[None, :]).sum(axis=1)

        ax1.plot(times, overall_mean, label=f'EIR={eir}', linewidth=2)

    ax1.set_xlabel('Time (years)')
    ax1.set_ylabel('Mean Immunity Level')
    ax1.set_title('Immunity Building Over Time\n(Population Average)')
    ax1.legend()
    ax1.set_ylim(0, 2)
    ax1.set_yticks([0, 1, 2])
    ax1.set_yticklabels(['Low', 'Medium', 'High'])
    ax1.grid(True, alpha=0.3)

    # Plot 2: Immunity distribution by age at equilibrium (high EIR)
    ax2 = axes[0, 1]
    jax_params = params_to_jax(params, target_eir=100)
    times, imm_dist = run_with_trajectory(jax_params, years=years)
    final_dist = imm_dist[-1]  # Shape: (4, 3)

    x = np.arange(N_AGES)
    width = 0.25
    for i, (label, color) in enumerate(zip(immunity_labels, colors)):
        ax2.bar(x + i*width, final_dist[:, i], width, label=label, color=color)

    ax2.set_xlabel('Age Group')
    ax2.set_ylabel('Fraction of Population')
    ax2.set_title(f'Equilibrium Immunity Distribution by Age\n(EIR=100, Year {years})')
    ax2.set_xticks(x + width)
    ax2.set_xticklabels(age_labels)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    # Plot 3: Time evolution of immunity distribution (children <5)
    ax3 = axes[1, 0]
    jax_params = params_to_jax(params, target_eir=50)
    times, imm_dist = run_with_trajectory(jax_params, years=years)

    age_idx = 0  # Children <5
    for i, (label, color) in enumerate(zip(immunity_labels, colors)):
        ax3.fill_between(times, 0, imm_dist[:, age_idx, i],
                         alpha=0.7 if i == 0 else 0.5,
                         label=label, color=color)
        # Stack the areas
        if i > 0:
            ax3.fill_between(times,
                             imm_dist[:, age_idx, :i].sum(axis=1),
                             imm_dist[:, age_idx, :i+1].sum(axis=1),
                             alpha=0.7, color=color)

    # Replot as stacked area
    ax3.clear()
    bottom = np.zeros(len(times))
    for i, (label, color) in enumerate(zip(immunity_labels, colors)):
        ax3.fill_between(times, bottom, bottom + imm_dist[:, age_idx, i],
                         label=label, color=color, alpha=0.8)
        bottom += imm_dist[:, age_idx, i]

    ax3.set_xlabel('Time (years)')
    ax3.set_ylabel('Fraction of Population')
    ax3.set_title(f'Immunity Evolution in Children (<5 years)\n(EIR=50)')
    ax3.legend(loc='right')
    ax3.set_ylim(0, 1)
    ax3.grid(True, alpha=0.3)

    # Plot 4: Compare immunity building rate effect
    ax4 = axes[1, 1]

    build_rates = [0.001, 0.002, 0.005, 0.01]
    for build_rate in build_rates:
        params_modified = Parameters()
        params_modified.immunity_build_rate = build_rate
        jax_params = params_to_jax(params_modified, target_eir=50)
        times, imm_dist = run_with_trajectory(jax_params, years=years)

        # Mean immunity for adults (age 15-50)
        mean_imm = compute_mean_immunity(imm_dist)
        ax4.plot(times, mean_imm[:, 2], label=f'rate={build_rate}', linewidth=2)

    ax4.set_xlabel('Time (years)')
    ax4.set_ylabel('Mean Immunity Level')
    ax4.set_title('Effect of Immunity Build Rate\n(Adults 15-50, EIR=50)')
    ax4.legend()
    ax4.set_ylim(0, 2)
    ax4.set_yticks([0, 1, 2])
    ax4.set_yticklabels(['Low', 'Medium', 'High'])
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")

    plt.show()
    return fig


def plot_age_immunity_profile(
    eirs: List[float] = [5, 20, 50, 100],
    years: int = 30,
    save_path: str = None,
):
    """
    Create a plot showing equilibrium immunity profiles by age for different EIRs.
    This shows the characteristic pattern where immunity increases with age.
    """
    params = Parameters()

    fig, ax = plt.subplots(figsize=(10, 6))

    age_midpoints = [2.5, 10, 32.5, 75]  # Midpoints of age bins

    for eir in eirs:
        jax_params = params_to_jax(params, target_eir=eir)
        times, imm_dist = run_with_trajectory(jax_params, years=years)

        # Get final equilibrium distribution
        final_dist = imm_dist[-1]  # (4, 3)
        mean_imm = compute_mean_immunity(imm_dist[-1:, :, :])[0]  # (4,)

        ax.plot(age_midpoints, mean_imm, 'o-', label=f'EIR={eir}',
                linewidth=2, markersize=8)

    ax.set_xlabel('Age (years)', fontsize=12)
    ax.set_ylabel('Mean Immunity Level', fontsize=12)
    ax.set_title('Equilibrium Immunity by Age\n(Higher EIR = Faster Immunity Acquisition)', fontsize=14)
    ax.legend(title='Annual EIR')
    ax.set_ylim(0, 2.1)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(['Low', 'Medium', 'High'])
    ax.set_xlim(0, 80)
    ax.grid(True, alpha=0.3)

    # Add annotation
    ax.annotate('Older individuals have\nmore exposure history',
                xy=(60, 1.8), fontsize=10, ha='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")

    plt.show()
    return fig


if __name__ == "__main__":
    print("Generating immunity building visualizations...")
    print("This may take a minute as it runs multiple simulations.\n")

    # Main 4-panel figure
    plot_immunity_building(
        eirs=[5, 20, 50, 100],
        years=20,
        save_path="immunity_building_dynamics.png"
    )

    # Age-immunity profile
    plot_age_immunity_profile(
        eirs=[5, 20, 50, 100],
        years=30,
        save_path="immunity_age_profile.png"
    )
