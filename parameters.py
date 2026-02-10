"""
Default parameters for compartmental malaria model.
Values derived from EMOD defaults where applicable.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Dict
import numpy as np


@dataclass
class Parameters:
    """Model parameters with EMOD-based defaults."""

    # --- Population structure ---
    population: int = 10000
    age_bins: List[float] = field(default_factory=lambda: [0, 5, 15, 50, 100])
    # Fraction of population in each age bin (stationary age distribution)
    age_distribution: List[float] = field(
        default_factory=lambda: [0.15, 0.25, 0.45, 0.15]
    )
    # Surface-area biting multiplier by age group (from EMOD SusceptibilityVector)
    # Values computed at bin midpoints: 0-5yr=0.25, 5-15yr=0.57, 15-50yr=1.0, 50+=1.0
    age_biting_mult: List[float] = field(
        default_factory=lambda: [0.25, 0.57, 1.0, 1.0]
    )

    # --- Immunity levels ---
    # Number of immunity levels (default 5 for finer granularity)
    n_immunity: int = 5

    # Functional parameters for immunity arrays (used to generate arrays of length n_immunity)
    # immunity_protection: 0 at low, max at high (saturating curve)
    immunity_protection_max: float = 0.7
    immunity_protection_rate: float = 3.0  # Saturation rate

    # immunity_clearance_mult: linear interpolation from low to high
    # Values derived from EMOD infection duration distributions by immunity level
    immunity_clearance_low: float = 1.0
    immunity_clearance_high: float = 2.1

    # infectiousness: linear interpolation from high (at low immunity) to low (at high immunity)
    infectiousness_early_low: float = 0.7  # Value at lowest immunity
    infectiousness_early_high: float = 0.2  # Value at highest immunity
    infectiousness_late_low: float = 0.3
    infectiousness_late_high: float = 0.05

    # detection: linear interpolation from high (at low immunity) to low (at high immunity)
    detection_early_low: float = 0.95
    detection_early_high: float = 0.70
    detection_late_low: float = 0.60
    detection_late_high: float = 0.20

    # clinical_prob: linear interpolation from high (at low immunity) to low (at high immunity)
    clinical_prob_early_low: float = 0.5
    clinical_prob_early_high: float = 0.05
    clinical_prob_late_low: float = 0.1
    clinical_prob_late_high: float = 0.01

    # Legacy discrete arrays (kept for backward compatibility, overridden by generate_immunity_arrays)
    # Protection from infection by immunity level (L, M, H)
    immunity_protection: List[float] = field(default_factory=lambda: [0.0, 0.3, 0.6])
    # Protection from clinical symptoms by immunity level
    immunity_clinical_protection: List[float] = field(
        default_factory=lambda: [0.0, 0.4, 0.7]
    )
    # Clearance rate multiplier by immunity level
    immunity_clearance_mult: List[float] = field(
        default_factory=lambda: [1.0, 1.5, 2.5]
    )

    # --- Immunity dynamics ---
    # Rate of immunity building with exposure (per infection-day)
    immunity_build_rate: float = 0.002
    # Saturation rate for immunity building (higher = faster saturation at high immunity)
    # Build rate decreases as exp(-saturation * immunity_frac)
    immunity_build_saturation: float = 2.0
    # Rate of immunity waning without exposure (per day)
    immunity_wane_rate: float = 1.0 / (5 * 365)  # ~5 year half-life
    # MOI effect on immunity building rate [1 infection, 2 infections, 3+ infections]
    moi_immunity_mult: Tuple[float, float, float] = (1.0, 1.2, 1.4)

    # --- Infection dynamics ---
    # Input EIR mode: when > 0, directly sets force of infection instead of using vector dynamics
    input_eir: float = 0.0  # Annual input EIR (infectious bites/person/year); 0 = use vector dynamics
    # Base clearance rate for single infection (per day)
    base_clearance_rate: float = 1.0 / 190  # ~190 day duration at lowest immunity (from EMOD)

    # --- Early/Late infection stages ---
    # Early stage: acute phase with higher parasite density
    # Late stage: chronic phase with lower parasite density
    early_stage_duration: float = 30.0  # Days in early stage
    early_to_late_rate: float = 1.0 / 30  # Transition rate per day

    # --- Stage-specific parameters by immunity level [Low, Med, High] ---
    # All values are placeholders - will be set by calibration

    # Detection probability (RDT sensitivity)
    detection_early: List[float] = field(
        default_factory=lambda: [0.95, 0.90, 0.80]
    )
    detection_late: List[float] = field(
        default_factory=lambda: [0.60, 0.45, 0.30]
    )

    # Infectiousness (probability vector becomes infected per bite)
    infectiousness_early: List[float] = field(
        default_factory=lambda: [0.7, 0.5, 0.3]
    )
    infectiousness_late: List[float] = field(
        default_factory=lambda: [0.3, 0.2, 0.1]
    )

    # Clinical probability (fraction symptomatic)
    clinical_prob_early: List[float] = field(
        default_factory=lambda: [0.5, 0.3, 0.1]
    )
    clinical_prob_late: List[float] = field(
        default_factory=lambda: [0.1, 0.05, 0.02]
    )

    # Age-specific multipliers for clinical probability [<5, 5-15, 15-50, 50+]
    age_clinical_mult: List[float] = field(
        default_factory=lambda: [1.5, 1.2, 1.0, 1.1]
    )

    # MOI multipliers (applied to detection, infectiousness, clinical)
    moi_mult: List[float] = field(
        default_factory=lambda: [1.0, 1.1, 1.2]
    )

    # --- Vector parameters ---
    # Biting rate (bites per mosquito per day)
    biting_rate: float = 0.3
    # Vector-to-human transmission probability per bite
    vector_to_human_prob: float = 0.3
    # Extrinsic incubation period (days)
    eip_days: float = 10.0
    # Adult vector mortality rate (per day)
    vector_mortality: float = 0.1  # ~10 day lifespan
    # Larval development time (days)
    larval_duration: float = 10.0
    # Eggs per gonotrophic cycle
    eggs_per_batch: float = 100.0
    # Gonotrophic cycle length (days)
    gonotrophic_days: float = 3.0
    # Fraction of biting indoors
    indoor_biting_fraction: float = 0.8

    # --- Larval habitat ---
    # Monthly larval carrying capacity (will be scaled by this)
    # Default: constant throughout year; user can override with 12 values
    monthly_larval_capacity: List[float] = field(
        default_factory=lambda: [1.0] * 12
    )
    # Base larval capacity (scales monthly values)
    base_larval_capacity: float = 100000.0
    # Larval density-dependent mortality parameter
    larval_mortality_k: float = 0.1

    # --- Treatment ---
    # Daily rate of treatment-seeking for symptomatic individuals
    # ~0.03/day means ~30% of clinical cases eventually treated over 30 days
    treatment_seeking_rate: float = 0.03
    drug_efficacy: float = 0.95  # Probability of clearance given treatment

    # --- Demographics ---
    # 35.25 per 1000 per year (typical sub-Saharan Africa)
    birth_rate: float = 35.25 / 1000 / 365  # ~0.0000966 per capita per day
    death_rate: float = 35.25 / 1000 / 365  # ~0.0000966 per capita per day
    # Age-specific death rate multipliers (higher for young and old)
    # Normalized so weighted average = 1.0 given age_distribution [0.15, 0.25, 0.45, 0.15]
    age_death_mult: List[float] = field(default_factory=lambda: [1.5, 0.4, 0.75, 2.25])

    # --- Simulation ---
    dt: float = 1.0  # Time step in days

    def get_larval_capacity(self, day: int) -> float:
        """Get larval capacity for a given day of year."""
        month = (day % 365) // 30  # Approximate month (0-11)
        month = min(month, 11)
        return self.base_larval_capacity * self.monthly_larval_capacity[month]

    def to_dict(self) -> dict:
        """Convert parameters to dictionary."""
        return {
            k: (list(v) if isinstance(v, np.ndarray) else v)
            for k, v in self.__dict__.items()
        }

    def generate_immunity_arrays(self) -> Dict[str, np.ndarray]:
        """
        Generate immunity-indexed arrays from functional parameters.

        Uses functional forms (linear interpolation or saturating curves) to generate
        arrays of length n_immunity from the functional parameters. This allows
        calibrating just the endpoints while supporting any number of immunity levels.

        Returns:
            Dict with numpy arrays for all immunity-indexed parameters
        """
        n = self.n_immunity
        if n > 1:
            frac = np.arange(n) / (n - 1)  # [0, 0.25, 0.5, 0.75, 1] for n=5
        else:
            frac = np.array([0.0])

        # immunity_protection: saturating curve (0 at low, max at high)
        # Using 1 - exp(-rate * frac) form for smooth saturation
        immunity_protection = self.immunity_protection_max * (
            1 - np.exp(-self.immunity_protection_rate * frac)
        )

        # immunity_clearance_mult: linear interpolation
        immunity_clearance_mult = (
            self.immunity_clearance_low +
            (self.immunity_clearance_high - self.immunity_clearance_low) * frac
        )

        # infectiousness: linear interpolation (decreasing with immunity)
        infectiousness_early = (
            self.infectiousness_early_low +
            (self.infectiousness_early_high - self.infectiousness_early_low) * frac
        )
        infectiousness_late = (
            self.infectiousness_late_low +
            (self.infectiousness_late_high - self.infectiousness_late_low) * frac
        )

        # detection: linear interpolation (decreasing with immunity)
        detection_early = (
            self.detection_early_low +
            (self.detection_early_high - self.detection_early_low) * frac
        )
        detection_late = (
            self.detection_late_low +
            (self.detection_late_high - self.detection_late_low) * frac
        )

        # clinical_prob: linear interpolation (decreasing with immunity)
        clinical_prob_early = (
            self.clinical_prob_early_low +
            (self.clinical_prob_early_high - self.clinical_prob_early_low) * frac
        )
        clinical_prob_late = (
            self.clinical_prob_late_low +
            (self.clinical_prob_late_high - self.clinical_prob_late_low) * frac
        )

        return {
            'immunity_protection': immunity_protection.astype(np.float32),
            'immunity_clearance_mult': immunity_clearance_mult.astype(np.float32),
            'infectiousness_early': infectiousness_early.astype(np.float32),
            'infectiousness_late': infectiousness_late.astype(np.float32),
            'detection_early': detection_early.astype(np.float32),
            'detection_late': detection_late.astype(np.float32),
            'clinical_prob_early': clinical_prob_early.astype(np.float32),
            'clinical_prob_late': clinical_prob_late.astype(np.float32),
        }

    def to_jax_arrays(self) -> dict:
        """
        Convert parameter arrays to JAX arrays for use with JAX-based model.

        Returns a dictionary of JAX-compatible arrays. This pre-converts arrays
        once to avoid repeated conversion overhead during calibration.

        Returns:
            Dict with JAX arrays for array-valued parameters
        """
        try:
            import jax.numpy as jnp
        except ImportError:
            raise ImportError("JAX is required for to_jax_arrays(). Install with: pip install jax jaxlib")

        # Generate immunity arrays from functional parameters
        imm_arrays = self.generate_immunity_arrays()

        return {
            'immunity_protection': jnp.array(imm_arrays['immunity_protection'], dtype=jnp.float32),
            'immunity_clinical_protection': jnp.array(self.immunity_clinical_protection, dtype=jnp.float32),
            'immunity_clearance_mult': jnp.array(imm_arrays['immunity_clearance_mult'], dtype=jnp.float32),
            'detection_early': jnp.array(imm_arrays['detection_early'], dtype=jnp.float32),
            'detection_late': jnp.array(imm_arrays['detection_late'], dtype=jnp.float32),
            'infectiousness_early': jnp.array(imm_arrays['infectiousness_early'], dtype=jnp.float32),
            'infectiousness_late': jnp.array(imm_arrays['infectiousness_late'], dtype=jnp.float32),
            'clinical_prob_early': jnp.array(imm_arrays['clinical_prob_early'], dtype=jnp.float32),
            'clinical_prob_late': jnp.array(imm_arrays['clinical_prob_late'], dtype=jnp.float32),
            'age_clinical_mult': jnp.array(self.age_clinical_mult, dtype=jnp.float32),
            'moi_mult': jnp.array(self.moi_mult, dtype=jnp.float32),
            'age_distribution': jnp.array(self.age_distribution, dtype=jnp.float32),
            'age_death_mult': jnp.array(self.age_death_mult, dtype=jnp.float32),
            'monthly_larval_capacity': jnp.array(self.monthly_larval_capacity, dtype=jnp.float32),
        }
