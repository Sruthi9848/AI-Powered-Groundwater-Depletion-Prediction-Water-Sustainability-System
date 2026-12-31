"""Risk from trend of depth (positive slope = water table falling)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from config.thresholds import LEVELS, RiskThresholds


def assess_station(history: pd.DataFrame, t: RiskThresholds = RiskThresholds()) -> dict:
    """Theil-Sen slope of each season separately (removes seasonality), then the median."""
    h = history.dropna(subset=["gw_level_mbgl"])
    h = h[h.year > h.year.max() - t.trend_years]
    slopes = [theilslopes(g.gw_level_mbgl, g.year)[0] for _, g in h.groupby("slot")
              if g.year.nunique() >= t.min_years]
    latest = float(h.sort_values("period").gw_level_mbgl.iloc[-1]) if len(h) else np.nan
    if not slopes:
        return {"risk": "Insufficient data", "slope_m_per_year": np.nan,
                "latest_mbgl": latest, "reason": f"Needs {t.min_years}+ years per season."}
    slope = float(np.median(slopes))
    level = int(slope > t.moderate_slope) + int(slope > t.high_slope) + int(slope > t.critical_slope)
    reason = f"Depth changing {slope:+.2f} m/year over up to {t.trend_years} years"
    if slope > t.moderate_slope and latest > t.deep_level_m and level < 3:
        level += 1
        reason += f"; raised one level (deeper than {t.deep_level_m:g} m)"
    return {"risk": LEVELS[level], "slope_m_per_year": slope, "latest_mbgl": latest,
            "reason": reason + "."}


def assess_all(panel: pd.DataFrame, t: RiskThresholds = RiskThresholds()) -> pd.DataFrame:
    rows = []
    for sid, g in panel.groupby("station_id"):
        first = g.iloc[0]
        rows.append({"station_id": sid, "state": first["state"], "district": first["district"],
                     "latitude": first.get("latitude"), "longitude": first.get("longitude"),
                     **assess_station(g, t)})
    return pd.DataFrame(rows)


def district_summary(stations: pd.DataFrame) -> pd.DataFrame:
    s = stations.assign(high=stations.risk.isin(["High", "Critical"]))
    return (s.groupby(["state", "district"], as_index=False)
            .agg(stations=("station_id", "size"), median_slope=("slope_m_per_year", "median"),
                 high_or_critical=("high", "sum"))
            .sort_values("median_slope", ascending=False))
