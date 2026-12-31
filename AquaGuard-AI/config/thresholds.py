"""Analytical risk thresholds (NOT official CGWB categories). Edit to suit the region."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RiskThresholds:
    moderate_slope: float = 0.0   # m/year of deepening above which risk is Moderate
    high_slope: float = 0.25
    critical_slope: float = 0.5
    deep_level_m: float = 20.0    # deepening wells deeper than this go up one level
    trend_years: int = 5
    min_years: int = 3


LEVELS = ("Low", "Moderate", "High", "Critical")
COLORS = {"Low": "#2e7d32", "Moderate": "#f9a825", "High": "#ef6c00", "Critical": "#c62828",
          "Insufficient data": "#9e9e9e"}
