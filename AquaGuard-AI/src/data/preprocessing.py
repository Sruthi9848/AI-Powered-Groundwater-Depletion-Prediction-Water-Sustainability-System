"""Cleaning and alignment to CGWB monitoring seasons."""
from __future__ import annotations

import numpy as np
import pandas as pd

SEASONS = ("January", "Pre-monsoon", "August", "November")
# calendar month -> season slot: Jan-Feb, Mar-Jun, Jul-Sep, Oct-Dec
MONTH_TO_SLOT = {1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 1, 7: 2, 8: 2, 9: 2, 10: 3, 11: 3, 12: 3}


def add_period(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["year"] = out["obs_date"].dt.year
    out["slot"] = out["obs_date"].dt.month.map(MONTH_TO_SLOT)
    out["period"] = out["year"] * 4 + out["slot"]
    return out


def clean_groundwater(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row per station per season. Returns (clean data, what was changed)."""
    n0 = len(df)
    out = df.drop_duplicates()
    dupes = n0 - len(out)
    bad = out["obs_date"].isna() | out["gw_level_mbgl"].isna()
    out = add_period(out[~bad])
    keep = [c for c in ("station_name", "state", "district", "block", "latitude", "longitude",
                        "is_synthetic") if c in out.columns]
    agg = {c: (c, "first") for c in keep}
    agg.update(gw_level_mbgl=("gw_level_mbgl", "median"), obs_date=("obs_date", "max"))
    grouped = out.groupby(["station_id", "period"], as_index=False).agg(**agg)
    grouped["year"] = grouped["period"] // 4
    grouped["slot"] = grouped["period"] % 4
    # Outliers are flagged (robust z-score per station), never silently removed.
    by = grouped.groupby("station_id")["gw_level_mbgl"]
    median = by.transform("median")
    mad = (grouped["gw_level_mbgl"] - median).abs().groupby(grouped["station_id"]).transform("median")
    grouped["is_outlier"] = (0.6745 * (grouped["gw_level_mbgl"] - median).abs()
                             / mad.replace(0, np.nan)) > 3.5
    log = {"input_rows": n0, "exact_duplicates_removed": dupes,
           "rows_without_date_or_level_removed": int(bad.sum()),
           "rows_after_seasonal_median": len(grouped),
           "outliers_flagged": int(grouped["is_outlier"].sum())}
    return grouped.sort_values(["station_id", "period"]).reset_index(drop=True), log


def seasonal_environment(env: pd.DataFrame) -> pd.DataFrame:
    """District totals of rainfall (and mean temperature) per monitoring season."""
    e = add_period(env.dropna(subset=["obs_date"]))
    agg = {}
    if "rainfall_mm" in e:
        agg["rainfall_mm"] = ("rainfall_mm", lambda s: s.sum(min_count=1))
    for col in ("tmax_c", "tmin_c"):
        if col in e:
            agg[col] = (col, "mean")
    return e.groupby(["state", "district", "period"], as_index=False).agg(**agg)
