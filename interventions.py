"""
Intervention classes for compartmental malaria model.

Each intervention tracks:
- Deployment time and coverage
- Time-varying efficacy (waning)
- Effects on model parameters
"""

from dataclasses import dataclass
from typing import Dict
import numpy as np


@dataclass
class ITN:
    """
    Insecticide-treated net intervention.

    Effects:
    - Blocking: Reduces effective biting rate
    - Killing: Increases vector mortality
    """

    deploy_day: float
    coverage: float = 0.8
    usage: float = 0.8  # Fraction using net when owned
    initial_blocking: float = 0.6
    initial_killing: float = 0.4
    halflife_years: float = 2.5  # Net efficacy decay

    def get_effects(self, t: float) -> Dict[str, float]:
        """Get intervention effects at time t."""
        if t < self.deploy_day:
            return {}

        # Waning efficacy
        days_since = t - self.deploy_day
        decay = np.exp(-days_since / (self.halflife_years * 365) * np.log(2))

        effective_coverage = self.coverage * self.usage

        return {
            "blocking": effective_coverage * self.initial_blocking * decay,
            "killing": effective_coverage * self.initial_killing * decay,
        }


@dataclass
class IRS:
    """
    Indoor residual spraying intervention.

    Effects:
    - Killing: Increases vector mortality for indoor-resting mosquitoes
    """

    deploy_day: float
    coverage: float = 0.8
    initial_killing: float = 0.7
    halflife_months: float = 4.0  # Spray efficacy decay

    def get_effects(self, t: float) -> Dict[str, float]:
        """Get intervention effects at time t."""
        if t < self.deploy_day:
            return {}

        # Waning efficacy
        days_since = t - self.deploy_day
        decay = np.exp(-days_since / (self.halflife_months * 30) * np.log(2))

        return {
            "killing": self.coverage * self.initial_killing * decay,
        }


@dataclass
class Treatment:
    """
    Treatment/drug intervention (e.g., mass drug administration).

    Effects:
    - Clears infections in clinical compartments
    - Can provide temporary prophylaxis
    """

    deploy_day: float
    coverage: float = 0.8
    efficacy: float = 0.95
    prophylaxis_days: float = 14.0  # Post-treatment protection

    def get_effects(self, t: float) -> Dict[str, float]:
        """Get intervention effects at time t."""
        if t < self.deploy_day:
            return {}

        days_since = t - self.deploy_day

        # Treatment is a pulse - enhanced treatment seeking
        # Modeled as increased treatment rate multiplier during campaign
        if days_since < 7:  # 1-week campaign
            return {
                "treatment_mult": self.coverage / 0.3,  # Boost relative to baseline
            }

        # Post-treatment prophylaxis (waning protection)
        if days_since < self.prophylaxis_days:
            protection = 0.9 * (1 - days_since / self.prophylaxis_days)
            return {
                "vaccine_protection": protection * self.coverage * self.efficacy,
            }

        return {}


@dataclass
class Vaccine:
    """
    Pre-erythrocytic vaccine (RTS,S style).

    Effects:
    - Reduces probability of infection on exposure
    - Optional transmission-blocking component
    """

    deploy_day: float
    coverage: float = 0.8
    initial_efficacy: float = 0.5
    halflife_years: float = 2.0
    transmission_blocking: float = 0.0  # TBV component (0-1)

    def get_effects(self, t: float) -> Dict[str, float]:
        """Get intervention effects at time t."""
        if t < self.deploy_day:
            return {}

        # Waning efficacy
        days_since = t - self.deploy_day
        decay = np.exp(-days_since / (self.halflife_years * 365) * np.log(2))

        effects = {
            "vaccine_protection": self.coverage * self.initial_efficacy * decay,
        }

        if self.transmission_blocking > 0:
            effects["transmission_blocking"] = (
                self.coverage * self.transmission_blocking * decay
            )

        return effects


@dataclass
class SMC:
    """
    Seasonal malaria chemoprevention.

    Applied cyclically during high transmission season.
    """

    start_month: int = 7  # Month to start (0-indexed, July)
    n_months: int = 4  # Number of months of SMC
    coverage: float = 0.8
    efficacy: float = 0.9
    cycle_days: float = 28.0  # Days between doses

    def get_effects(self, t: float) -> Dict[str, float]:
        """Get intervention effects at time t."""
        # Determine current month
        day_of_year = t % 365
        current_month = int(day_of_year / 30)

        # Check if in SMC season
        end_month = (self.start_month + self.n_months) % 12
        if self.start_month <= end_month:
            in_season = self.start_month <= current_month < end_month
        else:
            in_season = current_month >= self.start_month or current_month < end_month

        if not in_season:
            return {}

        # SMC provides protection that wanes between doses
        days_in_season = day_of_year - self.start_month * 30
        if days_in_season < 0:
            days_in_season += 365

        days_since_dose = days_in_season % self.cycle_days

        # Protection wanes linearly between doses
        protection = self.efficacy * max(0, 1 - days_since_dose / self.cycle_days)

        return {
            "vaccine_protection": self.coverage * protection,
        }


class InterventionSchedule:
    """
    Manages multiple interventions with deployment schedules.
    """

    def __init__(self):
        self.interventions: Dict[str, object] = {}

    def add(self, name: str, intervention) -> None:
        """Add an intervention to the schedule."""
        self.interventions[name] = intervention

    def remove(self, name: str) -> None:
        """Remove an intervention from the schedule."""
        if name in self.interventions:
            del self.interventions[name]

    def get_all_effects(self, t: float) -> Dict[str, Dict[str, float]]:
        """Get effects from all interventions at time t."""
        return {name: interv.get_effects(t) for name, interv in self.interventions.items()}

    def __iter__(self):
        return iter(self.interventions.items())
