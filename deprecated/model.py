"""
Main compartmental malaria model class.

DEPRECATED: This scipy/numba backend is superseded by the JAX backend
(model_jax.py + dynamics_jax_vectorized.py) which supports autodiff
calibration, immunity building, and age-dependent biting.
"""

import numpy as np
from scipy.integrate import solve_ivp
from typing import Dict, List, Optional, Tuple

from ..parameters import Parameters
from .dynamics import (
    compute_derivatives,
    initialize_state,
    N_TOTAL,
    N_AGES,
    N_IMMUNITY,
    N_MOI,
    IDX_V_L,
    IDX_V_S,
    IDX_V_E,
    IDX_V_I,
    idx_S,
    idx_I_Early,
    idx_I_Late,
)
from ..interventions import InterventionSchedule


class CompartmentalMalariaModel:
    """
    Compartmental malaria transmission model.

    88 compartments:
    - 84 human (4 ages x 3 immunity x (S + 3 MOI early + 3 MOI late))
    - 4 vector (larvae, susceptible, exposed, infectious)

    Early stage: Acute infection with higher detectability, infectiousness, clinical probability
    Late stage: Chronic infection with lower detectability, infectiousness, clinical probability
    """

    def __init__(self, params: Optional[Parameters] = None):
        """
        Initialize model.

        Args:
            params: Model parameters. If None, uses defaults.
        """
        self.params = params or Parameters()
        self.interventions = InterventionSchedule()
        self.state: Optional[np.ndarray] = None
        self.history: List[Tuple[float, np.ndarray]] = []

    def initialize(self, initial_prevalence: float = 0.1) -> None:
        """
        Initialize model state.

        Args:
            initial_prevalence: Initial infection prevalence (0-1)
        """
        self.state = initialize_state(self.params, initial_prevalence)
        self.history = [(0.0, self.state.copy())]

    def add_intervention(self, name: str, intervention) -> None:
        """Add an intervention to the model."""
        self.interventions.add(name, intervention)

    def remove_intervention(self, name: str) -> None:
        """Remove an intervention from the model."""
        self.interventions.remove(name)

    def _derivatives(self, t: float, y: np.ndarray) -> np.ndarray:
        """Compute derivatives with current interventions."""
        return compute_derivatives(
            t, y, self.params, dict(self.interventions.interventions)
        )

    def run(
        self,
        duration_days: float,
        dt_output: float = 1.0,
        method: str = "RK45",
    ) -> Dict[str, np.ndarray]:
        """
        Run simulation.

        Args:
            duration_days: Simulation duration in days
            dt_output: Output time step in days
            method: Integration method (RK45, BDF, etc.)

        Returns:
            Dictionary with time series of key outputs
        """
        if self.state is None:
            self.initialize()

        t_start = self.history[-1][0] if self.history else 0.0
        t_end = t_start + duration_days
        t_eval = np.arange(t_start, t_end + dt_output, dt_output)
        t_eval = t_eval[t_eval <= t_end]  # Ensure within t_span

        # Solve ODE system
        sol = solve_ivp(
            self._derivatives,
            (t_start, t_end),
            self.state,
            method=method,
            t_eval=t_eval,
            dense_output=True,
            max_step=1.0,  # Max 1 day steps for intervention changes
        )

        # Store final state
        self.state = sol.y[:, -1]
        for i, t in enumerate(sol.t):
            self.history.append((t, sol.y[:, i]))

        # Compute outputs
        return self._compute_outputs(sol.t, sol.y)

    def _compute_outputs(
        self, times: np.ndarray, states: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Compute output time series from state trajectory.

        Args:
            times: Time points
            states: State array (N_TOTAL x n_times)

        Returns:
            Dictionary of output arrays
        """
        n_times = len(times)

        # Initialize output arrays
        outputs = {
            "time": times,
            "prevalence": np.zeros(n_times),
            "prevalence_by_age": np.zeros((N_AGES, n_times)),
            "detected_prevalence": np.zeros(n_times),
            "detected_prevalence_by_age": np.zeros((N_AGES, n_times)),
            "clinical_prevalence": np.zeros(n_times),
            "clinical_by_age": np.zeros((N_AGES, n_times)),
            "clinical_incidence": np.zeros(n_times),
            "clinical_incidence_by_age": np.zeros((N_AGES, n_times)),
            "early_stage_fraction": np.zeros(n_times),
            "moi_distribution": np.zeros((N_MOI, n_times)),
            "immunity_distribution": np.zeros((N_IMMUNITY, n_times)),
            "vector_larvae": np.zeros(n_times),
            "vector_infectious": np.zeros(n_times),
            "vector_total": np.zeros(n_times),
            "bites_per_day": np.zeros(n_times),
            "infectious_bites_per_day": np.zeros(n_times),
            "eir": np.zeros(n_times),
            "population": np.zeros(n_times),
        }

        for t_idx in range(n_times):
            y = states[:, t_idx]

            # Total population
            total_pop = 0.0
            total_infected = 0.0
            total_early = 0.0
            total_late = 0.0
            total_clinical = 0.0
            total_detected = 0.0
            total_new_infections = 0.0

            for a in range(N_AGES):
                age_pop = 0.0
                age_infected = 0.0
                age_early = 0.0
                age_late = 0.0
                age_clinical = 0.0
                age_detected = 0.0
                age_new_infections = 0.0

                for i in range(N_IMMUNITY):
                    age_pop += y[idx_S(a, i)]
                    outputs["immunity_distribution"][i, t_idx] += y[idx_S(a, i)]

                    for m in range(N_MOI):
                        early_val = y[idx_I_Early(a, i, m)]
                        late_val = y[idx_I_Late(a, i, m)]

                        age_pop += early_val + late_val
                        age_infected += early_val + late_val
                        age_early += early_val
                        age_late += late_val

                        outputs["moi_distribution"][m, t_idx] += early_val + late_val
                        outputs["immunity_distribution"][i, t_idx] += early_val + late_val

                        # Stage-specific detection probability (RDT+)
                        moi_mult = self.params.moi_mult[m]
                        detect_early = min(
                            self.params.detection_early[i] * moi_mult,
                            1.0
                        )
                        detect_late = min(
                            self.params.detection_late[i] * moi_mult,
                            1.0
                        )
                        age_detected += early_val * detect_early + late_val * detect_late

                        # Stage-specific clinical prevalence (probability-weighted)
                        age_mult = self.params.age_clinical_mult[a]
                        clin_early = min(
                            self.params.clinical_prob_early[i] * age_mult * moi_mult,
                            1.0
                        )
                        clin_late = min(
                            self.params.clinical_prob_late[i] * age_mult * moi_mult,
                            1.0
                        )
                        age_clinical += early_val * clin_early + late_val * clin_late

                        # New infections (early MOI=1 compartment inflow approximation)
                        # This is an approximation - actual incidence would need FOI
                        if m == 0:
                            age_new_infections += self.params.early_to_late_rate * early_val

                total_pop += age_pop
                total_infected += age_infected
                total_early += age_early
                total_late += age_late
                total_clinical += age_clinical
                total_detected += age_detected
                total_new_infections += age_new_infections

                if age_pop > 0:
                    outputs["prevalence_by_age"][a, t_idx] = age_infected / age_pop
                    outputs["clinical_by_age"][a, t_idx] = age_clinical / age_pop
                    outputs["detected_prevalence_by_age"][a, t_idx] = age_detected / age_pop
                    # Clinical incidence approximation (new infections * clinical probability)
                    # This is a simplification - true incidence needs FOI tracking
                    avg_clin_prob = 0.0
                    if age_infected > 0:
                        avg_clin_prob = age_clinical / age_infected
                    outputs["clinical_incidence_by_age"][a, t_idx] = (
                        age_new_infections / age_pop * avg_clin_prob * 1000 * 365
                    )

            outputs["population"][t_idx] = total_pop
            if total_pop > 0:
                outputs["prevalence"][t_idx] = total_infected / total_pop
                outputs["clinical_prevalence"][t_idx] = total_clinical / total_pop
                outputs["detected_prevalence"][t_idx] = total_detected / total_pop
                outputs["clinical_incidence"][t_idx] = (
                    total_new_infections / total_pop * (total_clinical / max(total_infected, 1)) * 1000 * 365
                )
            if total_infected > 0:
                outputs["early_stage_fraction"][t_idx] = total_early / total_infected

            # Normalize distributions
            if total_infected > 0:
                outputs["moi_distribution"][:, t_idx] /= total_infected
            if total_pop > 0:
                outputs["immunity_distribution"][:, t_idx] /= total_pop

            # Vector outputs
            outputs["vector_larvae"][t_idx] = y[IDX_V_L]
            outputs["vector_infectious"][t_idx] = y[IDX_V_I]
            adult_vectors = y[IDX_V_S] + y[IDX_V_E] + y[IDX_V_I]
            outputs["vector_total"][t_idx] = adult_vectors

            # Bite rates per person per day
            if total_pop > 0:
                outputs["bites_per_day"][t_idx] = (
                    self.params.biting_rate * adult_vectors / total_pop
                )
                if adult_vectors > 0:
                    infectious_frac = y[IDX_V_I] / adult_vectors
                    outputs["infectious_bites_per_day"][t_idx] = (
                        self.params.biting_rate * adult_vectors * infectious_frac / total_pop
                    )

            # EIR (infectious bites per person per day)
            if total_pop > 0 and adult_vectors > 0:
                infectious_frac = y[IDX_V_I] / adult_vectors
                outputs["eir"][t_idx] = (
                    self.params.biting_rate
                    * adult_vectors
                    / total_pop
                    * infectious_frac
                )

        return outputs

    def get_state_summary(self) -> Dict[str, float]:
        """Get summary of current state."""
        if self.state is None:
            return {}

        y = self.state

        total_pop = 0.0
        total_susceptible = 0.0
        total_infected = 0.0
        total_early = 0.0
        total_late = 0.0

        for a in range(N_AGES):
            for i in range(N_IMMUNITY):
                total_susceptible += y[idx_S(a, i)]
                for m in range(N_MOI):
                    early = y[idx_I_Early(a, i, m)]
                    late = y[idx_I_Late(a, i, m)]
                    total_infected += early + late
                    total_early += early
                    total_late += late

        total_pop = total_susceptible + total_infected

        return {
            "population": total_pop,
            "susceptible": total_susceptible,
            "infected": total_infected,
            "early_stage": total_early,
            "late_stage": total_late,
            "prevalence": total_infected / total_pop if total_pop > 0 else 0,
            "early_fraction": total_early / total_infected if total_infected > 0 else 0,
            "vector_larvae": y[IDX_V_L],
            "vector_susceptible": y[IDX_V_S],
            "vector_exposed": y[IDX_V_E],
            "vector_infectious": y[IDX_V_I],
        }

    def set_monthly_larval_capacity(self, capacities: List[float]) -> None:
        """
        Set monthly larval carrying capacity.

        Args:
            capacities: List of 12 values (one per month), relative to base
        """
        if len(capacities) != 12:
            raise ValueError("Must provide 12 monthly capacity values")
        self.params.monthly_larval_capacity = list(capacities)

    def reset(self) -> None:
        """Reset model to initial state."""
        self.state = None
        self.history = []
        self.interventions = InterventionSchedule()
