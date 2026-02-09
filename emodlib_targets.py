"""
Generate calibration targets from emodlib simulations.

Runs individual-based simulations using emodlib (EMOD's Python hooks)
to generate ground-truth data for calibrating the compartmental model.
"""

import json
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from pathlib import Path

# emodlib imports
from emodlib.malaria import IntrahostComponent, create_config


# Constants
N_PFEMP1_VARIANTS = 1000  # Default number of PfEMP1 major variants in EMOD
IMMUNITY_THRESHOLDS = (0.2, 0.4, 0.6, 0.8)  # 5 bins: 0-20%, 20-40%, 40-60%, 60-80%, 80-100%
AGE_BINS = [0, 5, 15, 50, 100]  # Age group boundaries in years
RDT_THRESHOLD = 100.0  # Parasite density threshold for RDT positivity
FEVER_THRESHOLD = 37.5  # Celsius threshold for clinical case

# Age-dependent biting rates (from EMOD SusceptibilityVector.h)
# Raw values represent relative surface area / attractiveness by age
# Values at age bin midpoints: 2.5yr->0.25, 10yr->0.57, 32.5yr->1.0, 75yr->1.0
# Used directly for cohort simulations (cohort embedded in larger population)
AGE_BITING_RATE = [0.25, 0.57, 1.0, 1.0]


@dataclass
class Individual:
    """Represents a single human in the simulation."""
    ic: IntrahostComponent
    age_days: float = 0.0

    @property
    def age_years(self) -> float:
        return self.age_days / 365.0

    @property
    def age_bin(self) -> int:
        """Get age bin index (0-3)."""
        age_y = self.age_years
        for i in range(len(AGE_BINS) - 1):
            if age_y < AGE_BINS[i + 1]:
                return i
        return len(AGE_BINS) - 2

    @property
    def immunity_fraction(self) -> float:
        """Fraction of PfEMP1 variants with non-zero antibody capacity."""
        try:
            # active_pfemp1_major_antibodies is a list of antibody objects
            # Length = number of variants seen
            active = self.ic.susceptibility.active_pfemp1_major_antibodies
            return len(active) / N_PFEMP1_VARIANTS
        except AttributeError:
            return 0.0

    @property
    def immunity_level(self) -> int:
        """Get immunity level: 0-4 based on IMMUNITY_THRESHOLDS."""
        frac = self.immunity_fraction
        for i, thresh in enumerate(IMMUNITY_THRESHOLDS):
            if frac < thresh:
                return i
        return len(IMMUNITY_THRESHOLDS)

    @property
    def is_infected(self) -> bool:
        """True if has any infection."""
        return self.ic.parasite_density > 0

    @property
    def is_rdt_positive(self) -> bool:
        """True if detectable by RDT."""
        return self.ic.parasite_density >= RDT_THRESHOLD

    @property
    def is_clinical(self) -> bool:
        """True if has clinical symptoms (fever)."""
        try:
            return self.ic.susceptibility.fever_celsius > FEVER_THRESHOLD
        except AttributeError:
            return self.ic.fever_temperature > FEVER_THRESHOLD

    @property
    def moi(self) -> int:
        """Multiplicity of infection (capped at 3 for binning)."""
        return min(self.ic.n_infections, 3)

    @property
    def infectiousness(self) -> float:
        """Infectiousness to vectors."""
        return self.ic.infectiousness


class EmodlibSimulation:
    """
    Population-level simulation using emodlib IntrahostComponents.

    Tracks a population of individuals, challenges them based on EIR,
    and extracts calibration targets stratified by age and immunity.
    """

    def __init__(
        self,
        n_individuals: int = 1000,
        birth_rate: float = 35.25 / 1000 / 365,  # per capita per day
        death_rate: float = 35.25 / 1000 / 365,
        age_distribution: List[float] = None,
    ):
        """
        Initialize simulation.

        Args:
            n_individuals: Target population size
            birth_rate: Birth rate per capita per day
            death_rate: Death rate per capita per day
            age_distribution: Initial age distribution by bin
        """
        self.n_individuals = n_individuals
        self.birth_rate = birth_rate
        self.death_rate = death_rate
        self.age_distribution = age_distribution or [0.15, 0.25, 0.45, 0.15]

        self.population: List[Individual] = []
        self.day = 0
        self.rng = np.random.default_rng(42)

        # Create emodlib config (shared by all IntrahostComponents)
        self.config = create_config()

        # Tracking
        self.daily_eir = []
        self.daily_prevalence = []

    def initialize_population(self, initial_ages: bool = True) -> None:
        """
        Create initial population.

        Args:
            initial_ages: If True, distribute ages according to distribution.
                         If False, all start at age 0.
        """
        self.population = []

        for i in range(self.n_individuals):
            ic = IntrahostComponent.create(self.config)

            if initial_ages:
                # Assign initial age based on distribution
                age_bin = self.rng.choice(
                    len(self.age_distribution),
                    p=self.age_distribution
                )
                # Random age within bin
                low_age = AGE_BINS[age_bin]
                high_age = AGE_BINS[age_bin + 1]
                age_years = self.rng.uniform(low_age, high_age)
                age_days = age_years * 365
            else:
                age_days = 0.0

            self.population.append(Individual(ic=ic, age_days=age_days))

    def _handle_demographics(self, dt: float = 1.0) -> None:
        """Handle births and deaths to maintain population."""
        n_pop = len(self.population)

        # Deaths (age-independent for simplicity)
        n_deaths = self.rng.poisson(self.death_rate * n_pop * dt)
        if n_deaths > 0:
            # Remove random individuals
            death_indices = self.rng.choice(
                n_pop, size=min(n_deaths, n_pop), replace=False
            )
            for idx in sorted(death_indices, reverse=True):
                self.population.pop(idx)

        # Births
        n_births = self.rng.poisson(self.birth_rate * n_pop * dt)
        for _ in range(n_births):
            ic = IntrahostComponent.create(self.config)
            self.population.append(Individual(ic=ic, age_days=0.0))

    def _age_population(self, dt: float = 1.0) -> None:
        """Age all individuals."""
        for ind in self.population:
            ind.age_days += dt

    def _challenge_population(self, eir: float, dt: float = 1.0) -> int:
        """
        Challenge population with infectious bites (age-dependent).

        Args:
            eir: Daily population-average EIR (infectious bites per person per day)
            dt: Time step in days

        Returns:
            Number of new infections
        """
        n_new_infections = 0

        for ind in self.population:
            # Age-dependent biting rate
            age_bin = ind.age_bin
            age_eir = eir * AGE_BITING_RATE[age_bin]

            # Each individual has probability = age_eir * dt of being bitten
            if self.rng.random() < age_eir * dt:
                # Challenge with infectious bite
                ind.ic.challenge_with_bites(1)
                n_new_infections += 1

        return n_new_infections

    def _update_infections(self, dt: float = 1.0) -> int:
        """
        Update within-host dynamics for all individuals.

        Returns:
            Number of individuals who died from severe disease
        """
        deaths_from_disease = []

        for i, ind in enumerate(self.population):
            # Check if individual is about to die (RBC depleted)
            if ind.ic.susceptibility.rbc_count <= 0:
                deaths_from_disease.append(i)
                continue
            try:
                ind.ic.update(dt)
            except RuntimeError:
                # Individual died from severe disease
                deaths_from_disease.append(i)

        # Remove dead individuals (reverse order to preserve indices)
        for idx in sorted(deaths_from_disease, reverse=True):
            self.population.pop(idx)

        return len(deaths_from_disease)

    def _compute_population_infectiousness(self) -> float:
        """Compute mean infectiousness of population."""
        total_inf = sum(ind.infectiousness for ind in self.population)
        return total_inf / len(self.population) if self.population else 0.0

    def run_day(self, eir: float, dt: float = 1.0) -> Dict[str, float]:
        """
        Run one day of simulation.

        Args:
            eir: Daily EIR for this day
            dt: Time step

        Returns:
            Daily summary statistics
        """
        # Challenge population
        n_new = self._challenge_population(eir, dt)

        # Update within-host dynamics (may kill some individuals)
        n_disease_deaths = self._update_infections(dt)

        # Age population
        self._age_population(dt)

        # Handle births/deaths (demographic) - only if rates > 0
        if self.birth_rate > 0 or self.death_rate > 0:
            self._handle_demographics(dt)

        # Compute daily stats
        n_pop = len(self.population)
        n_infected = sum(1 for ind in self.population if ind.is_infected)

        self.day += 1
        self.daily_eir.append(eir)
        self.daily_prevalence.append(n_infected / n_pop if n_pop > 0 else 0)

        return {
            "day": self.day,
            "population": n_pop,
            "n_infected": n_infected,
            "prevalence": n_infected / n_pop if n_pop > 0 else 0,
            "n_new_infections": n_new,
            "n_disease_deaths": n_disease_deaths,
            "mean_infectiousness": self._compute_population_infectiousness(),
        }

    def run_burnin(
        self,
        target_eir: float,
        years: int = 50,
        report_interval: int = 365,
        verbose: bool = True,
    ) -> None:
        """
        Run burn-in period to build up immunity.

        Args:
            target_eir: Target annual EIR
            years: Number of years to run
            report_interval: Days between progress reports
            verbose: Print detailed progress
        """
        import sys

        daily_eir = target_eir / 365.0
        total_days = years * 365

        print(f"Running {years}-year burn-in at annual EIR = {target_eir:.1f}...", flush=True)

        for day in range(total_days):
            result = self.run_day(daily_eir)

            if verbose and (day + 1) % 30 == 0:
                # Print progress every 30 days
                year = (day + 1) / 365
                sys.stdout.write(f"\r  Day {day+1}/{total_days} (Year {year:.1f}): pop={result['population']}, prev={result['prevalence']:.3f}")
                sys.stdout.flush()

            if (day + 1) % report_interval == 0:
                year = (day + 1) // 365
                prev = self.daily_prevalence[-1]
                print(f"\n  Year {year}: prevalence = {prev:.3f}", flush=True)

    def extract_calibration_targets(self, return_raw: bool = False):
        """
        Extract calibration targets from current population state.

        Args:
            return_raw: If True, also return raw count arrays for pooling
                across replicates.

        Returns:
            Dictionary of targets stratified by age and immunity.
            If return_raw is True, returns (targets_dict, raw_dict).
        """
        # Initialize storage
        n_ages = len(AGE_BINS) - 1
        n_imm = len(IMMUNITY_THRESHOLDS) + 1
        n_moi = 3

        # Counts by age x immunity
        counts = np.zeros((n_ages, n_imm))
        infected = np.zeros((n_ages, n_imm))
        rdt_positive = np.zeros((n_ages, n_imm))
        clinical = np.zeros((n_ages, n_imm))
        infectiousness_sum = np.zeros((n_ages, n_imm))

        # MOI distribution
        moi_counts = np.zeros((n_ages, n_imm, n_moi))

        # Immunity distribution by age
        imm_by_age = np.zeros((n_ages, n_imm))

        # Mean immunity (fraction) by age
        immunity_sum_by_age = np.zeros(n_ages)
        count_by_age = np.zeros(n_ages)

        for ind in self.population:
            a = ind.age_bin
            i = ind.immunity_level

            counts[a, i] += 1
            imm_by_age[a, i] += 1

            # Track immunity fraction for mean calculation
            immunity_sum_by_age[a] += ind.immunity_fraction
            count_by_age[a] += 1

            if ind.is_infected:
                infected[a, i] += 1
                infectiousness_sum[a, i] += ind.infectiousness

                m = min(ind.moi - 1, n_moi - 1)  # 0-indexed
                if m >= 0:
                    moi_counts[a, i, m] += 1

            if ind.is_rdt_positive:
                rdt_positive[a, i] += 1

            if ind.is_clinical:
                clinical[a, i] += 1

        # Compute fractions
        targets = {
            "age_bins": AGE_BINS,
            "immunity_thresholds": list(IMMUNITY_THRESHOLDS),
            "population_by_age_imm": counts.tolist(),
        }

        # True prevalence by age x immunity
        with np.errstate(divide='ignore', invalid='ignore'):
            true_prev = np.where(counts > 0, infected / counts, 0)
            rdt_prev = np.where(counts > 0, rdt_positive / counts, 0)
            clin_prev = np.where(counts > 0, clinical / counts, 0)
            mean_inf = np.where(infected > 0, infectiousness_sum / infected, 0)
            mean_immunity_by_age = np.where(count_by_age > 0,
                                            immunity_sum_by_age / count_by_age, 0)

        targets["true_prevalence"] = true_prev.tolist()
        targets["rdt_prevalence"] = rdt_prev.tolist()
        targets["clinical_prevalence"] = clin_prev.tolist()
        targets["mean_infectiousness"] = mean_inf.tolist()
        targets["mean_immunity_by_age"] = mean_immunity_by_age.tolist()

        # Marginal prevalence by age (summed over immunity levels)
        age_totals = counts.sum(axis=1)
        age_infected = infected.sum(axis=1)
        age_rdt = rdt_positive.sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            true_prev_by_age = np.where(age_totals > 0, age_infected / age_totals, 0)
            rdt_prev_by_age = np.where(age_totals > 0, age_rdt / age_totals, 0)
        targets["true_prevalence_by_age"] = true_prev_by_age.tolist()
        targets["rdt_prevalence_by_age"] = rdt_prev_by_age.tolist()

        # Mean infectiousness by age x immunity (for infected individuals)
        targets["mean_infectiousness_by_age_imm"] = mean_inf.tolist()

        # MOI distribution (among infected)
        total_infected_by_ai = infected[:, :, np.newaxis]
        with np.errstate(divide='ignore', invalid='ignore'):
            moi_frac = np.where(total_infected_by_ai > 0,
                               moi_counts / total_infected_by_ai, 0)
        targets["moi_distribution"] = moi_frac.tolist()

        # Immunity distribution by age
        age_totals_2d = counts.sum(axis=1, keepdims=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            imm_dist = np.where(age_totals_2d > 0, imm_by_age / age_totals_2d, 0)
        targets["immunity_distribution"] = imm_dist.tolist()

        # Aggregate metrics
        total_pop = counts.sum()
        total_infected = infected.sum()
        total_rdt = rdt_positive.sum()
        total_clinical = clinical.sum()

        targets["overall"] = {
            "population": int(total_pop),
            "prevalence": float(total_infected / total_pop) if total_pop > 0 else 0,
            "rdt_prevalence": float(total_rdt / total_pop) if total_pop > 0 else 0,
            "clinical_prevalence": float(total_clinical / total_pop) if total_pop > 0 else 0,
            "annual_eir": float(np.sum(self.daily_eir[-365:])) if len(self.daily_eir) >= 365 else 0,
        }

        if return_raw:
            raw = {
                "counts": counts,
                "infected": infected,
                "rdt_positive": rdt_positive,
                "clinical": clinical,
                "infectiousness_sum": infectiousness_sum,
                "immunity_sum_by_age": immunity_sum_by_age,
                "count_by_age": count_by_age,
                "imm_by_age": imm_by_age,
                "moi_counts": moi_counts,
            }
            return targets, raw

        return targets


def run_eir_sweep(
    eir_levels: List[float] = None,
    n_individuals: int = 1000,
    burnin_years: int = 60,
    output_file: str = "emod_targets_age_biting.json",
) -> Dict[str, Dict]:
    """
    Run simulations at specific annual EIR levels with age-dependent biting.

    Args:
        eir_levels: List of annual EIR values (default: [5, 10, 20, 50, 100, 200])
        n_individuals: Population size per scenario
        burnin_years: Years of burn-in (60 years to have proper 50+ age group)
        output_file: Output JSON file path

    Returns:
        Dictionary with simplified targets keyed by "eir_X"
    """
    if eir_levels is None:
        eir_levels = [5, 10, 20, 50, 100, 200]

    all_targets = {}

    for eir in eir_levels:
        scenario_name = f"eir_{int(eir)}"
        print(f"\n{'='*60}")
        print(f"Running scenario: {scenario_name} (annual EIR={eir})")
        print(f"{'='*60}")

        # Create simulation - start everyone at age 0
        sim = EmodlibSimulation(n_individuals=n_individuals)
        sim.initialize_population(initial_ages=False)

        # Run burn-in with age-dependent biting
        sim.run_burnin(eir, years=burnin_years)

        # Extract full targets
        full_targets = sim.extract_calibration_targets()

        # Create simplified output for calibration
        simplified = {
            "annual_eir": eir,
            "true_prevalence_by_age": full_targets["true_prevalence_by_age"],
            "rdt_prevalence_by_age": full_targets["rdt_prevalence_by_age"],
            "mean_immunity_by_age": full_targets["mean_immunity_by_age"],
            "mean_infectiousness_by_age_imm": full_targets["mean_infectiousness_by_age_imm"],
            "immunity_distribution": full_targets["immunity_distribution"],
            "overall_prevalence": full_targets["overall"]["prevalence"],
        }

        all_targets[scenario_name] = simplified

        # Print summary
        print(f"\n  True prevalence by age: {simplified['true_prevalence_by_age']}")
        print(f"  RDT prevalence by age:  {simplified['rdt_prevalence_by_age']}")
        print(f"  Mean immunity by age:   {simplified['mean_immunity_by_age']}")

    # Save to file
    output_path = Path(output_file)
    with open(output_path, "w") as f:
        json.dump(all_targets, f, indent=2)
    print(f"\nSaved targets to: {output_path}")

    return all_targets


def _run_single_replicate(args):
    """
    Run one replicate simulation and return raw counts.

    Top-level function so it is picklable for multiprocessing.

    Args:
        args: Tuple of (eir, seed, n_individuals, burnin_years)

    Returns:
        Dictionary of raw numpy arrays from extract_calibration_targets.
    """
    eir, seed, n_individuals, burnin_years = args

    # Each worker creates its own config and simulation
    sim = EmodlibSimulation(n_individuals=n_individuals)
    sim.rng = np.random.default_rng(seed)
    sim.initialize_population(initial_ages=False)
    sim.run_burnin(eir, years=burnin_years, verbose=False)

    _, raw = sim.extract_calibration_targets(return_raw=True)
    # Convert numpy arrays to plain lists for pickling reliability
    return {k: v.tolist() for k, v in raw.items()}


def run_eir_sweep_replicated(
    eir_levels: List[float] = None,
    n_replicates: int = 100,
    n_individuals: int = 1000,
    burnin_years: int = 60,
    n_workers: int = None,
    output_file: str = "emod_targets_age_biting.json",
) -> Dict[str, Dict]:
    """
    Run replicated simulations at each EIR level and pool raw counts.

    Uses multiprocessing to parallelize replicates. Raw counts are
    accumulated across replicates before computing fractions, giving
    stable, unbiased targets.

    Args:
        eir_levels: List of annual EIR values
        n_replicates: Number of replicates per EIR level
        n_individuals: Population size per replicate
        burnin_years: Years of burn-in per replicate
        n_workers: Number of parallel workers (default: cpu_count)
        output_file: Output JSON file path

    Returns:
        Dictionary with targets keyed by "eir_X"
    """
    import multiprocessing

    if eir_levels is None:
        eir_levels = [5, 10, 20, 50, 100, 200]

    if n_workers is None:
        n_workers = multiprocessing.cpu_count()

    n_ages = len(AGE_BINS) - 1
    n_imm = len(IMMUNITY_THRESHOLDS) + 1
    n_moi = 3

    all_targets = {}

    for eir in eir_levels:
        scenario_name = f"eir_{int(eir)}"
        print(f"\n{'='*60}")
        print(f"Running scenario: {scenario_name} (annual EIR={eir})")
        print(f"  {n_replicates} replicates x {n_individuals} individuals, "
              f"{burnin_years}yr burn-in, {n_workers} workers")
        print(f"{'='*60}")

        # Build args for each replicate with unique seeds
        base_seed = int(eir * 10000)
        args_list = [
            (eir, base_seed + rep, n_individuals, burnin_years)
            for rep in range(n_replicates)
        ]

        # Run in parallel
        with multiprocessing.Pool(n_workers) as pool:
            raw_results = pool.map(_run_single_replicate, args_list)

        # Accumulate raw counts across replicates
        pooled = {
            "counts": np.zeros((n_ages, n_imm)),
            "infected": np.zeros((n_ages, n_imm)),
            "rdt_positive": np.zeros((n_ages, n_imm)),
            "clinical": np.zeros((n_ages, n_imm)),
            "infectiousness_sum": np.zeros((n_ages, n_imm)),
            "immunity_sum_by_age": np.zeros(n_ages),
            "count_by_age": np.zeros(n_ages),
            "imm_by_age": np.zeros((n_ages, n_imm)),
            "moi_counts": np.zeros((n_ages, n_imm, n_moi)),
        }

        # Also collect per-replicate fractions for standard error
        rep_rdt_prev_by_age = []
        rep_immunity_by_age = []

        for raw in raw_results:
            for key in pooled:
                pooled[key] += np.array(raw[key])

            # Compute per-replicate fractions for std err
            counts_r = np.array(raw["counts"])
            rdt_r = np.array(raw["rdt_positive"])
            count_by_age_r = np.array(raw["count_by_age"])
            imm_sum_r = np.array(raw["immunity_sum_by_age"])

            age_totals_r = counts_r.sum(axis=1)
            age_rdt_r = rdt_r.sum(axis=1)
            with np.errstate(divide='ignore', invalid='ignore'):
                rdt_prev_r = np.where(age_totals_r > 0, age_rdt_r / age_totals_r, 0)
                imm_r = np.where(count_by_age_r > 0, imm_sum_r / count_by_age_r, 0)
            rep_rdt_prev_by_age.append(rdt_prev_r)
            rep_immunity_by_age.append(imm_r)

        # Compute fractions from pooled counts
        counts = pooled["counts"]
        infected = pooled["infected"]
        rdt_positive = pooled["rdt_positive"]
        clinical = pooled["clinical"]
        infectiousness_sum = pooled["infectiousness_sum"]
        immunity_sum_by_age = pooled["immunity_sum_by_age"]
        count_by_age = pooled["count_by_age"]
        imm_by_age = pooled["imm_by_age"]
        moi_counts = pooled["moi_counts"]

        with np.errstate(divide='ignore', invalid='ignore'):
            mean_inf = np.where(infected > 0, infectiousness_sum / infected, 0)
            mean_immunity_by_age = np.where(
                count_by_age > 0, immunity_sum_by_age / count_by_age, 0
            )

        # Marginal prevalence by age
        age_totals = counts.sum(axis=1)
        age_infected = infected.sum(axis=1)
        age_rdt = rdt_positive.sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            true_prev_by_age = np.where(age_totals > 0, age_infected / age_totals, 0)
            rdt_prev_by_age = np.where(age_totals > 0, age_rdt / age_totals, 0)

        # Immunity distribution by age
        age_totals_2d = counts.sum(axis=1, keepdims=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            imm_dist = np.where(age_totals_2d > 0, imm_by_age / age_totals_2d, 0)

        # Standard errors from per-replicate fractions
        rep_rdt_arr = np.array(rep_rdt_prev_by_age)
        rep_imm_arr = np.array(rep_immunity_by_age)
        std_err_rdt = np.std(rep_rdt_arr, axis=0, ddof=1) / np.sqrt(n_replicates)
        std_err_imm = np.std(rep_imm_arr, axis=0, ddof=1) / np.sqrt(n_replicates)

        # Overall
        total_pop = counts.sum()
        total_infected = infected.sum()
        total_rdt = rdt_positive.sum()

        simplified = {
            "annual_eir": eir,
            "true_prevalence_by_age": true_prev_by_age.tolist(),
            "rdt_prevalence_by_age": rdt_prev_by_age.tolist(),
            "mean_immunity_by_age": mean_immunity_by_age.tolist(),
            "mean_infectiousness_by_age_imm": mean_inf.tolist(),
            "immunity_distribution": imm_dist.tolist(),
            "overall_prevalence": float(total_infected / total_pop) if total_pop > 0 else 0,
            "std_err_rdt_prevalence_by_age": std_err_rdt.tolist(),
            "std_err_mean_immunity_by_age": std_err_imm.tolist(),
        }

        all_targets[scenario_name] = simplified

        print(f"\n  True prevalence by age: "
              f"{[f'{v:.3f}' for v in simplified['true_prevalence_by_age']]}")
        print(f"  RDT prevalence by age:  "
              f"{[f'{v:.3f}' for v in simplified['rdt_prevalence_by_age']]}")
        print(f"  Mean immunity by age:   "
              f"{[f'{v:.3f}' for v in simplified['mean_immunity_by_age']]}")
        print(f"  SE(RDT prev):           "
              f"{[f'{v:.4f}' for v in simplified['std_err_rdt_prevalence_by_age']]}")
        print(f"  SE(mean immunity):      "
              f"{[f'{v:.4f}' for v in simplified['std_err_mean_immunity_by_age']]}")

        # Save after each EIR level so partial results survive interruption
        all_targets["_metadata"] = {
            "n_replicates": n_replicates,
            "n_individuals_per_replicate": n_individuals,
            "burnin_years": burnin_years,
            "age_bins": AGE_BINS,
            "age_biting_rate": AGE_BITING_RATE,
            "completed_eir_levels": [int(e) for e in eir_levels[:eir_levels.index(eir) + 1]],
        }

        output_path = Path(output_file)
        with open(output_path, "w") as f:
            json.dump(all_targets, f, indent=2)
        print(f"\n  Saved intermediate results to: {output_path}")

    return all_targets


def run_cohort_scenario(
    annual_eir: float = 50.0,
    n_individuals: int = 1000,
    years: int = 60,
    snapshot_ages: List[float] = None,
    verbose: bool = True,
) -> Dict:
    """
    Run a cohort simulation - everyone starts as naive infants, no demographics.

    Cohort is assumed embedded in a larger population, so age-dependent biting
    rates are applied directly (younger = less exposure due to smaller surface area).

    Args:
        annual_eir: Annual EIR experienced by adults (children get proportionally less)
        n_individuals: Cohort size
        years: Years to simulate (cohort will be this age at end)
        snapshot_ages: Ages (in years) at which to collect data (default: [2.5, 10, 32.5, 60])
        verbose: Print progress

    Returns:
        Dictionary with snapshots at each age
    """
    if snapshot_ages is None:
        snapshot_ages = [2.5, 10, 32.5, 60]

    print(f"Running cohort scenario: EIR={annual_eir}, n={n_individuals}, years={years}")
    print(f"  Snapshots at ages: {snapshot_ages}")

    # Cohort simulation: no births, no deaths (except disease mortality)
    sim = EmodlibSimulation(n_individuals=n_individuals, birth_rate=0, death_rate=0)
    sim.initialize_population(initial_ages=False)

    daily_eir = annual_eir / 365.0
    total_days = years * 365
    snapshot_days = [int(age * 365) for age in snapshot_ages]
    next_snapshot_idx = 0

    results = {"annual_eir": annual_eir, "snapshots": []}

    for day in range(total_days):
        result = sim.run_day(daily_eir)

        # Collect snapshot if we've reached a target age
        if next_snapshot_idx < len(snapshot_days) and day + 1 >= snapshot_days[next_snapshot_idx]:
            cohort_age = snapshot_ages[next_snapshot_idx]
            snapshot = _collect_cohort_snapshot(sim, cohort_age)
            results["snapshots"].append(snapshot)

            if verbose:
                print(f"\n  Age {cohort_age:.1f}yr: n={snapshot['n_alive']}, "
                      f"prev={snapshot['prevalence']:.3f}, "
                      f"mean_immunity={snapshot['mean_immunity']:.3f}")

            next_snapshot_idx += 1

        # Progress reporting
        if verbose and (day + 1) % 365 == 0:
            year = (day + 1) // 365
            print(f"  Year {year}: pop={result['population']}, prev={result['prevalence']:.3f}")

    return results


def _collect_cohort_snapshot(sim: 'EmodlibSimulation', cohort_age: float) -> Dict:
    """Collect metrics for a cohort at a specific age."""
    pop = sim.population
    n_alive = len(pop)

    if n_alive == 0:
        return {
            "cohort_age": cohort_age,
            "n_alive": 0,
            "prevalence": 0,
            "rdt_prevalence": 0,
            "clinical_prevalence": 0,
            "mean_immunity": 0,
            "immunity_distribution": [0] * 5,
            "mean_infectiousness": 0,
        }

    n_infected = sum(1 for ind in pop if ind.is_infected)
    n_rdt = sum(1 for ind in pop if ind.is_rdt_positive)
    n_clinical = sum(1 for ind in pop if ind.is_clinical)
    immunity_sum = sum(ind.immunity_fraction for ind in pop)

    # Immunity distribution (5 bins)
    imm_counts = [0] * 5
    for ind in pop:
        level = ind.immunity_level
        imm_counts[level] += 1
    imm_dist = [c / n_alive for c in imm_counts]

    # Mean infectiousness among infected
    inf_sum = sum(ind.infectiousness for ind in pop if ind.is_infected)

    return {
        "cohort_age": cohort_age,
        "n_alive": n_alive,
        "prevalence": n_infected / n_alive,
        "rdt_prevalence": n_rdt / n_alive,
        "clinical_prevalence": n_clinical / n_alive,
        "mean_immunity": immunity_sum / n_alive,
        "immunity_distribution": imm_dist,
        "mean_infectiousness": inf_sum / n_infected if n_infected > 0 else 0,
    }


def run_single_scenario(
    annual_eir: float = 50.0,
    n_individuals: int = 1000,
    burnin_years: int = 50,
    verbose: bool = True,
) -> Dict:
    """
    Run a single scenario for testing (legacy cross-sectional mode).

    Note: For cohort simulations, use run_cohort_scenario instead.
    """
    # Delegate to cohort scenario with snapshots at age bin midpoints
    return run_cohort_scenario(
        annual_eir=annual_eir,
        n_individuals=n_individuals,
        years=burnin_years,
        snapshot_ages=[2.5, 10, 32.5, min(burnin_years, 60)],
        verbose=verbose,
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        cmd = sys.argv[1]
        if cmd == "eir_sweep":
            # Run EIR-based sweep with age-dependent biting (single replicate)
            run_eir_sweep()
        elif cmd == "eir_sweep_100":
            # Run 100 replicates per EIR level, pooled counts
            run_eir_sweep_replicated(n_replicates=100)
        elif cmd == "test":
            # Quick test with single scenario
            run_single_scenario(annual_eir=50, n_individuals=100, burnin_years=10)
        else:
            print(f"Unknown command: {cmd}")
            print("Usage: python emodlib_targets.py [eir_sweep|eir_sweep_100|test]")
    else:
        # Default: run single test scenario
        run_single_scenario(annual_eir=50, n_individuals=100, burnin_years=10)
