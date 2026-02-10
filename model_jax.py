"""
JAX-based compartmental malaria model class.

Provides a model interface optimized for calibration with:
1. Fast single-run evaluation
2. Batched evaluation across multiple EIR scenarios
3. Compatibility with existing Parameters class
"""

import jax
import jax.numpy as jnp
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from functools import partial

from .parameters import Parameters
from .core_jax import (
    JAXParams,
    initialize_state_jax,
    compute_eir_jax,
    N_TOTAL,
    N_AGES,
    N_IMMUNITY,
    N_MOI,
    IDX_V_L,
    IDX_V_S,
    IDX_V_E,
    IDX_V_I,
    DEFAULT_N_IMMUNITY,
    compute_state_size,
    get_vector_indices,
)
from .dynamics_jax_vectorized import (
    run_model_vectorized,
    run_model_vectorized_jit,
    compute_prevalence_vectorized,
    compute_prevalence_by_age_vectorized,
    compute_detected_prevalence_by_age_vectorized,
    compute_derivatives_vectorized,
    _reshape_human_state,
)
from .interventions import InterventionSchedule


def params_to_jax(
    params: Parameters,
    target_eir: float = 50.0,
    seasonality: Optional[List[float]] = None,
    intervention_effects: Optional[Dict[str, float]] = None,
) -> JAXParams:
    """
    Convert Parameters object to JAXParams for use with JAX functions.

    Uses functional generation of immunity arrays based on params.n_immunity.

    Args:
        params: Standard Parameters object
        target_eir: Target annual EIR for scaling larval capacity
        seasonality: Monthly larval capacity multipliers (12 values)
        intervention_effects: Dict with 'itn_block', 'itn_kill', 'irs_kill',
                             'treatment_mult', 'vaccine_protect'

    Returns:
        JAXParams named tuple
    """
    if seasonality is None:
        seasonality = [1.0] * 12

    if intervention_effects is None:
        intervention_effects = {}

    # Compute intervention effects
    itn_block = intervention_effects.get('itn_block', 0.0)
    itn_kill = intervention_effects.get('itn_kill', 0.0)
    irs_kill = intervention_effects.get('irs_kill', 0.0)
    treatment_mult = intervention_effects.get('treatment_mult', 1.0)
    vaccine_protect = intervention_effects.get('vaccine_protect', 0.0)

    # Effective biting rate and vector mortality
    a_eff = params.biting_rate * (1 - itn_block * params.indoor_biting_fraction)
    mu_v_eff = (params.vector_mortality
                + itn_kill * params.indoor_biting_fraction
                + irs_kill * params.indoor_biting_fraction)

    # Scale larval capacity for target EIR
    avg_season = np.mean(seasonality)
    K_L = target_eir * 2000 / avg_season

    # Age widths for aging rates
    age_bins = np.array(params.age_bins)
    age_widths = age_bins[1:] - age_bins[:-1]

    # Generate immunity arrays from functional parameters
    imm_arrays = params.generate_immunity_arrays()

    return JAXParams(
        a_eff=float(a_eff),
        mu_v_eff=float(mu_v_eff),
        treatment_mult=float(treatment_mult),
        vaccine_protect=float(vaccine_protect),
        vector_to_human_prob=float(params.vector_to_human_prob),
        larval_duration=float(params.larval_duration),
        eip_days=float(params.eip_days),
        treatment_seeking_rate=float(params.treatment_seeking_rate),
        drug_efficacy=float(params.drug_efficacy),
        early_to_late_rate=float(params.early_to_late_rate),
        base_clearance_rate=float(params.base_clearance_rate),
        immunity_wane_rate=float(params.immunity_wane_rate),
        immunity_build_rate=float(params.immunity_build_rate),
        immunity_build_saturation=float(params.immunity_build_saturation),
        input_eir=float(params.input_eir),
        birth_rate=float(params.birth_rate),
        death_rate=float(params.death_rate),
        K_L=float(K_L),
        n_immunity=params.n_immunity,
        immunity_protection=jnp.array(imm_arrays['immunity_protection'], dtype=jnp.float32),
        immunity_clearance_mult=jnp.array(imm_arrays['immunity_clearance_mult'], dtype=jnp.float32),
        infectiousness_early=jnp.array(imm_arrays['infectiousness_early'], dtype=jnp.float32),
        infectiousness_late=jnp.array(imm_arrays['infectiousness_late'], dtype=jnp.float32),
        moi_mult=jnp.array(params.moi_mult, dtype=jnp.float32),
        moi_immunity_mult=jnp.array(params.moi_immunity_mult, dtype=jnp.float32),
        clinical_prob_early=jnp.array(imm_arrays['clinical_prob_early'], dtype=jnp.float32),
        clinical_prob_late=jnp.array(imm_arrays['clinical_prob_late'], dtype=jnp.float32),
        detection_early=jnp.array(imm_arrays['detection_early'], dtype=jnp.float32),
        detection_late=jnp.array(imm_arrays['detection_late'], dtype=jnp.float32),
        age_death_mult=jnp.array(params.age_death_mult, dtype=jnp.float32),
        age_clinical_mult=jnp.array(params.age_clinical_mult, dtype=jnp.float32),
        age_widths=jnp.array(age_widths, dtype=jnp.float32),
        age_biting_mult=jnp.array(params.age_biting_mult, dtype=jnp.float32),
        age_distribution=jnp.array(params.age_distribution, dtype=jnp.float32),
    )


def batch_params_to_jax(
    params: Parameters,
    eirs: List[float],
    seasonalities: Optional[List[List[float]]] = None,
) -> JAXParams:
    """
    Create batched JAXParams for multiple EIR scenarios.

    Args:
        params: Base Parameters object
        eirs: List of target annual EIRs
        seasonalities: List of monthly larval capacity profiles (or None for constant)

    Returns:
        JAXParams with batched arrays (batch_size, ...)
    """
    n_scenarios = len(eirs)
    if seasonalities is None:
        seasonalities = [[1.0] * 12] * n_scenarios

    # Build individual params and stack
    jax_params_list = [
        params_to_jax(params, eir, season)
        for eir, season in zip(eirs, seasonalities)
    ]

    # Stack scalar fields
    def stack_field(field_name):
        values = [getattr(p, field_name) for p in jax_params_list]
        if isinstance(values[0], jnp.ndarray):
            return jnp.stack(values)
        else:
            return jnp.array(values, dtype=jnp.float32)

    return JAXParams(
        a_eff=stack_field('a_eff'),
        mu_v_eff=stack_field('mu_v_eff'),
        treatment_mult=stack_field('treatment_mult'),
        vaccine_protect=stack_field('vaccine_protect'),
        vector_to_human_prob=stack_field('vector_to_human_prob'),
        larval_duration=stack_field('larval_duration'),
        eip_days=stack_field('eip_days'),
        treatment_seeking_rate=stack_field('treatment_seeking_rate'),
        drug_efficacy=stack_field('drug_efficacy'),
        early_to_late_rate=stack_field('early_to_late_rate'),
        base_clearance_rate=stack_field('base_clearance_rate'),
        immunity_wane_rate=stack_field('immunity_wane_rate'),
        immunity_build_rate=stack_field('immunity_build_rate'),
        immunity_build_saturation=stack_field('immunity_build_saturation'),
        input_eir=stack_field('input_eir'),
        birth_rate=stack_field('birth_rate'),
        death_rate=stack_field('death_rate'),
        K_L=stack_field('K_L'),
        n_immunity=jax_params_list[0].n_immunity,  # All scenarios share same n_immunity
        immunity_protection=stack_field('immunity_protection'),
        immunity_clearance_mult=stack_field('immunity_clearance_mult'),
        infectiousness_early=stack_field('infectiousness_early'),
        infectiousness_late=stack_field('infectiousness_late'),
        moi_mult=stack_field('moi_mult'),
        moi_immunity_mult=stack_field('moi_immunity_mult'),
        clinical_prob_early=stack_field('clinical_prob_early'),
        clinical_prob_late=stack_field('clinical_prob_late'),
        detection_early=stack_field('detection_early'),
        detection_late=stack_field('detection_late'),
        age_death_mult=stack_field('age_death_mult'),
        age_clinical_mult=stack_field('age_clinical_mult'),
        age_widths=stack_field('age_widths'),
        age_biting_mult=stack_field('age_biting_mult'),
        age_distribution=stack_field('age_distribution'),
    )


class CompartmentalMalariaModelJAX:
    """
    JAX-accelerated compartmental malaria model.

    Optimized for calibration workloads with fast equilibrium runs
    and batched scenario evaluation.
    """

    def __init__(self, params: Optional[Parameters] = None):
        """
        Initialize model.

        Args:
            params: Model parameters. If None, uses defaults.
        """
        self.params = params or Parameters()
        self.state: Optional[jnp.ndarray] = None
        self._jax_params: Optional[JAXParams] = None
        self.interventions = InterventionSchedule()
        self._current_time: float = 0.0

    def initialize(
        self,
        initial_prevalence: float = 0.1,
        target_eir: float = 50.0,
    ) -> None:
        """
        Initialize model state.

        Args:
            initial_prevalence: Initial infection prevalence (0-1)
            target_eir: Target annual EIR for equilibrium
        """
        self.state = initialize_state_jax(
            population=float(self.params.population),
            age_distribution=jnp.array(self.params.age_distribution),
            initial_prevalence=initial_prevalence,
            n_immunity=self.params.n_immunity,
        )
        self._jax_params = params_to_jax(self.params, target_eir)

    def run_to_equilibrium(
        self,
        years: int = 30,
        target_eir: float = 50.0,
        n_steps: int = 100,
    ) -> Dict[str, Any]:
        """
        Run model to equilibrium.

        Args:
            years: Number of years to simulate
            target_eir: Target annual EIR
            n_steps: Number of ODE solver time steps

        Returns:
            Dictionary with equilibrium outputs
        """
        if self.state is None:
            self.initialize(target_eir=target_eir)
        elif self._jax_params is None:
            self._jax_params = params_to_jax(self.params, target_eir)

        # Update K_L for target EIR
        self._jax_params = params_to_jax(self.params, target_eir)

        # Run to equilibrium using vectorized dynamics
        t_span = (0.0, float(years * 365))
        self.state = run_model_vectorized(self.state, t_span, self._jax_params, n_steps)

        return self._compute_outputs()

    def add_intervention(self, name: str, intervention) -> None:
        """Add an intervention to the model."""
        self.interventions.add(name, intervention)

    def remove_intervention(self, name: str) -> None:
        """Remove an intervention from the model."""
        self.interventions.remove(name)

    def run(
        self,
        duration_days: float,
        dt: float = 5.0,
        dt_output: float = 30.0,
    ) -> Dict[str, np.ndarray]:
        """
        Run time series simulation using Euler stepping.

        Args:
            duration_days: Simulation duration in days
            dt: Integration time step in days (default 5.0 for speed; use 1.0 for accuracy)
            dt_output: Output recording interval in days

        Returns:
            Dictionary with time series of key outputs matching deprecated API
        """
        if self.state is None:
            self.initialize()

        t_start = self._current_time
        t_end = t_start + duration_days

        # Collect output time points
        t_outputs = np.arange(t_start, t_end + dt_output, dt_output)
        t_outputs = t_outputs[t_outputs <= t_end]
        n_times = len(t_outputs)

        # Store states at output times
        recorded_states = []
        next_output_idx = 0

        state = self.state
        t = t_start
        prev_effects = None

        while t < t_end:
            # Record state at output times
            while next_output_idx < n_times and t >= t_outputs[next_output_idx] - dt * 0.5:
                recorded_states.append(np.array(state))
                next_output_idx += 1

            # Update intervention effects if any interventions are active
            if self.interventions.interventions:
                effects = self._aggregate_intervention_effects(t)
                if effects != prev_effects:
                    self._jax_params = self._apply_intervention_effects(effects)
                    prev_effects = effects

            # Euler step
            dy = compute_derivatives_vectorized(state, t, self._jax_params)
            state = state + dt * dy
            state = jnp.maximum(state, 0.0)
            t += dt

        # Record final state if needed
        while next_output_idx < n_times:
            recorded_states.append(np.array(state))
            next_output_idx += 1

        self.state = state
        self._current_time = t_end

        # Compute outputs from recorded states
        return self._compute_outputs_from_states(t_outputs[:len(recorded_states)],
                                                  recorded_states)

    def _aggregate_intervention_effects(self, t: float) -> Dict[str, float]:
        """Aggregate effects from all active interventions at time t."""
        itn_block = 0.0
        itn_kill = 0.0
        irs_kill = 0.0
        treatment_mult = 1.0
        vaccine_protect = 0.0

        all_effects = self.interventions.get_all_effects(t)
        for name, effects in all_effects.items():
            if "blocking" in effects:
                itn_block = max(itn_block, effects["blocking"])
            if "killing" in effects:
                if "ITN" in name or "itn" in name:
                    itn_kill = max(itn_kill, effects["killing"])
                elif "IRS" in name or "irs" in name:
                    irs_kill = max(irs_kill, effects["killing"])
                else:
                    # Generic killing -- add to IRS bucket
                    irs_kill += effects["killing"]
            if "treatment_mult" in effects:
                treatment_mult = effects["treatment_mult"]
            if "vaccine_protection" in effects:
                vaccine_protect = max(vaccine_protect, effects["vaccine_protection"])

        return {
            'itn_block': itn_block,
            'itn_kill': itn_kill,
            'irs_kill': irs_kill,
            'treatment_mult': treatment_mult,
            'vaccine_protect': vaccine_protect,
        }

    def _apply_intervention_effects(self, effects: Dict[str, float]) -> JAXParams:
        """Recompute JAXParams with intervention effects applied."""
        a_eff = self.params.biting_rate * (
            1 - effects['itn_block'] * self.params.indoor_biting_fraction
        )
        mu_v_eff = (
            self.params.vector_mortality
            + effects['itn_kill'] * self.params.indoor_biting_fraction
            + effects['irs_kill'] * self.params.indoor_biting_fraction
        )
        return self._jax_params._replace(
            a_eff=float(a_eff),
            mu_v_eff=float(mu_v_eff),
            treatment_mult=float(effects['treatment_mult']),
            vaccine_protect=float(effects['vaccine_protect']),
        )

    def _compute_outputs_from_states(
        self,
        times: np.ndarray,
        states: List[np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """
        Compute output time series from state snapshots.

        Args:
            times: Time points array
            states: List of state vectors (numpy arrays)

        Returns:
            Dictionary of output arrays matching deprecated API keys
        """
        n_times = len(times)
        n_immunity = self.params.n_immunity
        idx_v_l, idx_v_s, idx_v_e, idx_v_i = get_vector_indices(n_immunity)

        outputs = {
            "time": times,
            "prevalence": np.zeros(n_times),
            "prevalence_by_age": np.zeros((N_AGES, n_times)),
            "detected_prevalence": np.zeros(n_times),
            "detected_prevalence_by_age": np.zeros((N_AGES, n_times)),
            "clinical_incidence": np.zeros(n_times),
            "clinical_incidence_by_age": np.zeros((N_AGES, n_times)),
            "clinical_prevalence": np.zeros(n_times),
            "early_stage_fraction": np.zeros(n_times),
            "moi_distribution": np.zeros((N_MOI, n_times)),
            "immunity_distribution": np.zeros((n_immunity, n_times)),
            "vector_larvae": np.zeros(n_times),
            "vector_infectious": np.zeros(n_times),
            "vector_total": np.zeros(n_times),
            "bites_per_day": np.zeros(n_times),
            "infectious_bites_per_day": np.zeros(n_times),
            "eir": np.zeros(n_times),
            "population": np.zeros(n_times),
        }

        for t_idx, y_np in enumerate(states):
            y = jnp.array(y_np)

            # Reshape human state
            S, I_E, I_L = _reshape_human_state(y, n_immunity)
            S_np = np.array(S)
            I_E_np = np.array(I_E)
            I_L_np = np.array(I_L)

            # Population by age
            N_age = S_np.sum(axis=1) + I_E_np.sum(axis=(1, 2)) + I_L_np.sum(axis=(1, 2))
            total_pop = N_age.sum()
            outputs["population"][t_idx] = total_pop

            if total_pop <= 0:
                continue

            # Prevalence by age
            infected_by_age = I_E_np.sum(axis=(1, 2)) + I_L_np.sum(axis=(1, 2))
            total_infected = infected_by_age.sum()
            total_early = I_E_np.sum()
            total_late = I_L_np.sum()

            for a in range(N_AGES):
                if N_age[a] > 0:
                    outputs["prevalence_by_age"][a, t_idx] = infected_by_age[a] / N_age[a]
            outputs["prevalence"][t_idx] = total_infected / total_pop

            # Detected prevalence by age
            det_early = np.array(self._jax_params.detection_early)  # (n_immunity,)
            det_late = np.array(self._jax_params.detection_late)
            detected_early = I_E_np * det_early[None, :, None]
            detected_late = I_L_np * det_late[None, :, None]
            detected_by_age = detected_early.sum(axis=(1, 2)) + detected_late.sum(axis=(1, 2))
            total_detected = detected_by_age.sum()
            for a in range(N_AGES):
                if N_age[a] > 0:
                    outputs["detected_prevalence_by_age"][a, t_idx] = detected_by_age[a] / N_age[a]
            outputs["detected_prevalence"][t_idx] = total_detected / total_pop

            # Clinical prevalence and incidence (matches deprecated model logic)
            clin_prob_early = np.array(self._jax_params.clinical_prob_early)  # (n_immunity,)
            clin_prob_late = np.array(self._jax_params.clinical_prob_late)
            age_clin_mult = np.array(self._jax_params.age_clinical_mult)  # (N_AGES,)

            total_clinical = 0.0
            total_new_infections = 0.0
            for a in range(N_AGES):
                age_clinical = 0.0
                age_new_infections = 0.0
                for i in range(n_immunity):
                    for m in range(N_MOI):
                        early_val = I_E_np[a, i, m]
                        late_val = I_L_np[a, i, m]
                        clin_e = min(clin_prob_early[i] * age_clin_mult[a], 1.0)
                        clin_l = min(clin_prob_late[i] * age_clin_mult[a], 1.0)
                        age_clinical += early_val * clin_e + late_val * clin_l
                        if m == 0:
                            age_new_infections += self.params.early_to_late_rate * early_val
                total_clinical += age_clinical
                if N_age[a] > 0 and infected_by_age[a] > 0:
                    avg_clin_prob = age_clinical / infected_by_age[a]
                    outputs["clinical_incidence_by_age"][a, t_idx] = (
                        age_new_infections / N_age[a] * avg_clin_prob * 1000 * 365
                    )

            outputs["clinical_prevalence"][t_idx] = total_clinical / total_pop
            if total_infected > 0:
                avg_clin_prob_total = total_clinical / total_infected
                outputs["clinical_incidence"][t_idx] = (
                    total_new_infections / total_pop * avg_clin_prob_total * 1000 * 365
                )

            # Early stage fraction
            if total_infected > 0:
                outputs["early_stage_fraction"][t_idx] = total_early / total_infected

            # MOI distribution
            moi_counts = I_E_np.sum(axis=(0, 1)) + I_L_np.sum(axis=(0, 1))  # (N_MOI,)
            if total_infected > 0:
                outputs["moi_distribution"][:, t_idx] = moi_counts / total_infected

            # Immunity distribution
            pop_by_imm = S_np.sum(axis=0) + I_E_np.sum(axis=(0, 2)) + I_L_np.sum(axis=(0, 2))
            outputs["immunity_distribution"][:, t_idx] = pop_by_imm / total_pop

            # Vector outputs
            outputs["vector_larvae"][t_idx] = y_np[idx_v_l]
            outputs["vector_infectious"][t_idx] = y_np[idx_v_i]
            adult_vectors = y_np[idx_v_s] + y_np[idx_v_e] + y_np[idx_v_i]
            outputs["vector_total"][t_idx] = adult_vectors

            # Bite rates
            if total_pop > 0:
                outputs["bites_per_day"][t_idx] = (
                    self.params.biting_rate * adult_vectors / total_pop
                )
                if adult_vectors > 0:
                    infectious_frac = y_np[idx_v_i] / adult_vectors
                    outputs["infectious_bites_per_day"][t_idx] = (
                        self.params.biting_rate * adult_vectors * infectious_frac / total_pop
                    )

            # EIR
            if total_pop > 0 and adult_vectors > 0:
                infectious_frac = y_np[idx_v_i] / adult_vectors
                outputs["eir"][t_idx] = (
                    self.params.biting_rate * adult_vectors / total_pop * infectious_frac
                )

        return outputs

    def _compute_outputs(self) -> Dict[str, Any]:
        """Compute output metrics from current state (equilibrium summary)."""
        state = self.state
        n_immunity = self.params.n_immunity

        # Convert to numpy for some calculations
        state_np = np.array(state)

        # Get vector indices for this n_immunity
        idx_v_l, idx_v_s, idx_v_e, idx_v_i = get_vector_indices(n_immunity)

        # Overall prevalence
        prevalence = float(compute_prevalence_vectorized(state, n_immunity))

        # Prevalence by age
        prev_by_age = compute_prevalence_by_age_vectorized(state, n_immunity)
        prev_by_age_list = [float(prev_by_age[i]) for i in range(N_AGES)]

        # EIR
        eir_daily = float(compute_eir_jax(state, self.params.biting_rate, n_immunity))

        # MOI distribution
        n_s = N_AGES * n_immunity
        n_ie = N_AGES * n_immunity * N_MOI
        moi_counts = np.zeros(N_MOI)
        for a in range(N_AGES):
            for i in range(n_immunity):
                for m in range(N_MOI):
                    ie_idx = n_s + a * (n_immunity * N_MOI) + i * N_MOI + m
                    il_idx = n_s + n_ie + a * (n_immunity * N_MOI) + i * N_MOI + m
                    moi_counts[m] += state_np[ie_idx] + state_np[il_idx]
        total_infected = np.sum(moi_counts)
        moi_dist = moi_counts / total_infected if total_infected > 0 else moi_counts

        return {
            'prevalence': prevalence,
            'prevalence_by_age': prev_by_age_list,
            'eir_daily': eir_daily,
            'eir_annual': eir_daily * 365,
            'moi_distribution': list(moi_dist),
            'vector_larvae': float(state_np[idx_v_l]),
            'vector_infectious': float(state_np[idx_v_i]),
            'vector_total': float(state_np[idx_v_s] + state_np[idx_v_e] + state_np[idx_v_i]),
        }

    def get_state_summary(self) -> Dict[str, float]:
        """Get summary of current state."""
        if self.state is None:
            return {}

        n_immunity = self.params.n_immunity
        state_np = np.array(self.state)
        S, I_E, I_L = _reshape_human_state(self.state, n_immunity)
        S_np = np.array(S)
        I_E_np = np.array(I_E)
        I_L_np = np.array(I_L)

        total_susceptible = S_np.sum()
        total_early = I_E_np.sum()
        total_late = I_L_np.sum()
        total_infected = total_early + total_late
        total_pop = total_susceptible + total_infected

        idx_v_l, idx_v_s, idx_v_e, idx_v_i = get_vector_indices(n_immunity)

        return {
            "population": float(total_pop),
            "susceptible": float(total_susceptible),
            "infected": float(total_infected),
            "early_stage": float(total_early),
            "late_stage": float(total_late),
            "prevalence": float(total_infected / total_pop) if total_pop > 0 else 0.0,
            "early_fraction": float(total_early / total_infected) if total_infected > 0 else 0.0,
            "vector_larvae": float(state_np[idx_v_l]),
            "vector_susceptible": float(state_np[idx_v_s]),
            "vector_exposed": float(state_np[idx_v_e]),
            "vector_infectious": float(state_np[idx_v_i]),
        }

    def reset(self) -> None:
        """Reset model to initial state."""
        self.state = None
        self._jax_params = None
        self.interventions = InterventionSchedule()
        self._current_time = 0.0


def run_scenarios_batch(
    params: Parameters,
    eirs: List[float],
    years: int = 30,
    initial_prevalence: float = 0.2,
    n_steps: int = 100,
) -> List[Dict[str, Any]]:
    """
    Run multiple EIR scenarios in parallel using vmap.

    This is the key function for fast calibration - runs all scenarios
    in a single vectorized call.

    Args:
        params: Base Parameters object
        eirs: List of target annual EIRs
        years: Years to run each scenario
        initial_prevalence: Initial infection prevalence
        n_steps: ODE solver steps

    Returns:
        List of output dictionaries, one per scenario
    """
    n_scenarios = len(eirs)

    # Initialize states for all scenarios
    y0_list = [
        initialize_state_jax(
            population=float(params.population),
            age_distribution=jnp.array(params.age_distribution),
            initial_prevalence=initial_prevalence,
            n_immunity=params.n_immunity,
        )
        for _ in range(n_scenarios)
    ]
    y0_batch = jnp.stack(y0_list)

    # Create batched params
    params_batch = batch_params_to_jax(params, eirs)

    # Run all scenarios in parallel
    t_span = (0.0, float(years * 365))

    # Use vmap for parallel execution
    def run_single(y0, p):
        return run_model_vectorized(y0, t_span, p, n_steps)

    # vmap over both y0 and params
    vmapped_run = jax.vmap(run_single)
    final_states = vmapped_run(y0_batch, params_batch)

    # Compute outputs for each scenario
    n_immunity = params.n_immunity
    outputs = []
    for idx in range(n_scenarios):
        state = final_states[idx]
        state_np = np.array(state)

        # Prevalence
        prevalence = float(compute_prevalence_vectorized(state, n_immunity))
        prev_by_age = compute_prevalence_by_age_vectorized(state, n_immunity)

        # EIR
        eir_daily = float(compute_eir_jax(state, params.biting_rate, n_immunity))

        outputs.append({
            'target_eir': eirs[idx],
            'prevalence': prevalence,
            'prevalence_by_age': [float(prev_by_age[i]) for i in range(N_AGES)],
            'eir_daily': eir_daily,
            'eir_annual': eir_daily * 365,
        })

    return outputs


def run_scenarios_sequential(
    params: Parameters,
    eirs: List[float],
    years: int = 30,
    initial_prevalence: float = 0.2,
    n_steps: int = 100,
) -> List[Dict[str, Any]]:
    """
    Run multiple EIR scenarios sequentially (fallback if batching fails).

    Args:
        params: Base Parameters object
        eirs: List of target annual EIRs
        years: Years to run each scenario
        initial_prevalence: Initial infection prevalence
        n_steps: ODE solver steps

    Returns:
        List of output dictionaries, one per scenario
    """
    outputs = []

    for eir in eirs:
        model = CompartmentalMalariaModelJAX(params)
        model.initialize(initial_prevalence=initial_prevalence, target_eir=eir)
        result = model.run_to_equilibrium(years=years, target_eir=eir, n_steps=n_steps)
        result['target_eir'] = eir
        outputs.append(result)

    return outputs


def run_scenarios_vmapped(
    jax_params: JAXParams,
    target_eirs: jnp.ndarray,
    years: int = 30,
    n_steps: int = 100,
    population: float = 10000.0,
    initial_prevalence: float = 0.2,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Run multiple EIR scenarios in parallel using vmap.

    This is optimized for autodiff calibration - returns JAX arrays
    that maintain gradient flow.

    Args:
        jax_params: JAXParams with model parameters (shared across scenarios)
        target_eirs: Array of target annual EIRs (n_scenarios,)
        years: Years to simulate
        n_steps: ODE solver steps
        population: Human population size
        initial_prevalence: Initial infection prevalence

    Returns:
        Tuple of:
        - final_states: (n_scenarios, state_size) array of final state vectors
        - prevalences_by_age: (n_scenarios, 4) array of prevalence by age
    """
    age_dist = jnp.array([0.15, 0.25, 0.45, 0.15])
    t_span = (0.0, float(years * 365))
    n_immunity = jax_params.n_immunity

    def run_single_eir(target_eir):
        # Scale K_L for target EIR
        scaled_params = jax_params._replace(K_L=target_eir * 2000.0)

        # Initialize state
        y0 = initialize_state_jax(
            population=population,
            age_distribution=age_dist,
            initial_prevalence=initial_prevalence,
            n_immunity=n_immunity,
        )

        # Run to equilibrium using vectorized dynamics
        final_state = run_model_vectorized(y0, t_span, scaled_params, n_steps)

        # Compute prevalence by age
        prev_by_age = compute_prevalence_by_age_vectorized(final_state, n_immunity)

        return final_state, prev_by_age

    # vmap over target EIRs
    vmapped_run = jax.vmap(run_single_eir)
    final_states, prevalences = vmapped_run(target_eirs)

    return final_states, prevalences


def run_scenarios_vmapped_with_outputs(
    params: Parameters,
    eirs: List[float],
    years: int = 30,
    n_steps: int = 100,
) -> List[Dict[str, Any]]:
    """
    Run multiple scenarios using vmap and return structured outputs.

    This is the user-facing function that wraps run_scenarios_vmapped
    and converts results to dict format.

    Args:
        params: Parameters object
        eirs: List of target EIRs
        years: Simulation years
        n_steps: ODE steps

    Returns:
        List of output dicts, one per scenario
    """
    jax_params = params_to_jax(params, target_eir=50.0)  # K_L will be overridden
    target_eirs = jnp.array(eirs, dtype=jnp.float32)

    final_states, prevalences = run_scenarios_vmapped(
        jax_params, target_eirs, years, n_steps,
        population=float(params.population),
    )

    n_immunity = params.n_immunity
    outputs = []
    for i, eir in enumerate(eirs):
        state = final_states[i]
        prev_by_age = prevalences[i]

        eir_daily = float(compute_eir_jax(state, params.biting_rate, n_immunity))
        overall_prev = float(compute_prevalence_vectorized(state, n_immunity))

        outputs.append({
            'target_eir': eir,
            'prevalence': overall_prev,
            'prevalence_by_age': [float(prev_by_age[j]) for j in range(N_AGES)],
            'eir_daily': eir_daily,
            'eir_annual': eir_daily * 365,
        })

    return outputs


def benchmark_jax_vs_scipy(
    params: Optional[Parameters] = None,
    eir: float = 50.0,
    years: int = 30,
    n_runs: int = 5,
) -> Dict[str, float]:
    """
    Benchmark JAX implementation against scipy baseline.

    Returns timing comparison.
    """
    import time
    from .model import CompartmentalMalariaModel

    if params is None:
        params = Parameters()

    # Warm up JAX
    model_jax = CompartmentalMalariaModelJAX(params)
    model_jax.initialize(target_eir=eir)
    _ = model_jax.run_to_equilibrium(years=years, target_eir=eir)

    # Time JAX
    jax_times = []
    for _ in range(n_runs):
        model_jax = CompartmentalMalariaModelJAX(params)
        model_jax.initialize(target_eir=eir)
        start = time.perf_counter()
        _ = model_jax.run_to_equilibrium(years=years, target_eir=eir)
        jax_times.append(time.perf_counter() - start)

    # Time scipy (original)
    scipy_times = []
    for _ in range(n_runs):
        params.base_larval_capacity = eir * 2000
        model_scipy = CompartmentalMalariaModel(params)
        model_scipy.initialize(initial_prevalence=0.2)
        start = time.perf_counter()
        _ = model_scipy.run(duration_days=years * 365, dt_output=30)
        scipy_times.append(time.perf_counter() - start)

    return {
        'jax_mean': np.mean(jax_times),
        'jax_std': np.std(jax_times),
        'scipy_mean': np.mean(scipy_times),
        'scipy_std': np.std(scipy_times),
        'speedup': np.mean(scipy_times) / np.mean(jax_times),
    }
