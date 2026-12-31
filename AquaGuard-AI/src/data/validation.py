"""Read-only data-quality report for loaded groundwater data."""
from __future__ import annotations

import pandas as pd
from pydantic import BaseModel


class QualityReport(BaseModel):
    """Structured summary; reused later by the Data Analyst Agent."""

    rows: int
    stations: int
    districts: int
    date_min: str | None
    date_max: str | None
    missing_by_column: dict[str, int]
    invalid_dates: int
    unusable_levels: int
    negative_levels: int
    exact_duplicates: int
    conflicting_duplicates: int
    median_observations_per_station: float
    contains_synthetic: bool
    errors: list[str]
    warnings: list[str]

    @property
    def is_valid(self) -> bool:
        return not self.errors


def validate_groundwater(df: pd.DataFrame, min_observations: int = 12) -> QualityReport:
    """Inspect the data without changing it."""
    keys = ["station_id", "obs_date"]
    exact = int(df.duplicated().sum())
    unique = df.drop_duplicates().dropna(subset=["obs_date"])
    spread = unique.groupby(keys)["gw_level_mbgl"].nunique()
    conflicting = int((spread > 1).sum())
    per_station = df.dropna(subset=["obs_date", "gw_level_mbgl"]).groupby("station_id").size()

    invalid_dates = int(df["obs_date"].isna().sum())
    unusable = int(df["gw_level_mbgl"].isna().sum())
    negative = int((df["gw_level_mbgl"] < 0).sum())
    errors, warnings = [], []
    if invalid_dates == len(df):
        errors.append("No date could be parsed.")
    if unusable == len(df):
        errors.append("No numeric groundwater level found.")
    if invalid_dates:
        warnings.append(f"{invalid_dates} rows have missing or unreadable dates.")
    if unusable:
        warnings.append(f"{unusable} rows have no usable level (blank, dry or sentinel).")
    if negative:
        warnings.append(f"{negative} negative depths: check the source's sign convention.")
    if exact:
        warnings.append(f"{exact} exact duplicate rows.")
    if conflicting:
        warnings.append(f"{conflicting} station/date pairs have different levels.")
    short = int((per_station < min_observations).sum())
    if short:
        warnings.append(f"{short} stations have fewer than {min_observations} observations.")

    dates = df["obs_date"].dropna()
    return QualityReport(
        rows=len(df),
        stations=int(df["station_id"].nunique()),
        districts=len(df[["state", "district"]].drop_duplicates()),
        date_min=None if dates.empty else str(dates.min().date()),
        date_max=None if dates.empty else str(dates.max().date()),
        missing_by_column={c: int(n) for c, n in df.isna().sum().items() if n and c != "level_note"},
        invalid_dates=invalid_dates,
        unusable_levels=unusable,
        negative_levels=negative,
        exact_duplicates=exact,
        conflicting_duplicates=conflicting,
        median_observations_per_station=float(per_station.median()) if len(per_station) else 0.0,
        contains_synthetic=bool(df["is_synthetic"].any()),
        errors=errors,
        warnings=warnings,
    )
