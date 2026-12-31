"""Load CSV/Excel files and map them onto the project's canonical schema.

This module reads and labels data. It does not impute, drop or de-duplicate
rows; cleaning is a separate, visible step (Phase 2).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

from config.settings import (ENVIRONMENT_ALIASES, GROUNDWATER_ALIASES,
                             MISSING_SENTINELS, SYNTHETIC_TAG)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

# Wide-format headers such as "Jan-2019", "May_19", "Aug 2020".
_PERIOD_HEADER = re.compile(
    r"^\s*(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[\s\-_']*(\d{4}|\d{2})\s*$", re.I)


class DataLoadError(ValueError):
    """Raised when a file cannot be read or lacks required information."""


def _key(text: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def read_table(source: str | Path | IO[bytes], filename: str | None = None,
               sheet_name: str | int = 0) -> pd.DataFrame:
    """Read CSV, XLSX or XLS from a path or an uploaded file object."""
    name = filename or getattr(source, "name", None) or str(source)
    suffix = Path(name).suffix.lower()
    try:
        if suffix == ".csv":
            try:
                df = pd.read_csv(source, encoding="utf-8-sig")
            except UnicodeDecodeError:
                if hasattr(source, "seek"):
                    source.seek(0)
                df = pd.read_csv(source, encoding="cp1252")
        elif suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(source, sheet_name=sheet_name)
        else:
            raise DataLoadError(f"Unsupported file type '{suffix}'. Use .csv, .xlsx or .xls.")
    except DataLoadError:
        raise
    except Exception as exc:  # parser errors differ by engine
        raise DataLoadError(f"Could not read {name}: {exc}") from exc
    if df.empty:
        raise DataLoadError(f"{name} contains no data rows.")
    return df


def map_columns(df: pd.DataFrame, aliases: dict[str, tuple[str, ...]],
                overrides: dict[str, str] | None = None) -> pd.DataFrame:
    """Rename headers to canonical names. `overrides` maps canonical -> your header."""
    lookup = {_key(a): canon for canon, names in aliases.items() for a in (canon, *names)}
    rename: dict[str, str] = {}
    for canon, original in (overrides or {}).items():
        if original not in df.columns:
            raise DataLoadError(f"Mapped column '{original}' is not in the file.")
        rename[original] = canon
    for column in df.columns:
        canon = lookup.get(_key(column))
        if canon and column not in rename and canon not in rename.values():
            rename[column] = canon
    return df.rename(columns=rename)


def melt_wide_periods(df: pd.DataFrame) -> pd.DataFrame:
    """Turn month-year columns into (obs_date, gw_level_mbgl) rows."""
    periods = [c for c in df.columns if _PERIOD_HEADER.match(str(c))]
    if not periods:
        return df
    long = df.melt(id_vars=[c for c in df.columns if c not in periods], value_vars=periods,
                   var_name="period", value_name="gw_level_mbgl")

    def to_date(header: str) -> pd.Timestamp:
        month, year = _PERIOD_HEADER.match(header).groups()
        fmt = "%b %Y" if len(year) == 4 else "%b %y"
        return pd.to_datetime(f"{month[:3]} {year}", format=fmt)

    # The day is set to the 1st because these files record only the month.
    long["obs_date"] = long["period"].map(to_date)
    return long.drop(columns="period")


def parse_dates(values: pd.Series) -> pd.Series:
    """Parse ISO dates first, then day-first (Indian convention). Bad values -> NaT."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return values
    text = values.astype("string").str.strip()
    iso = text.str.match(r"^\d{4}-\d{1,2}-\d{1,2}", na=False)
    out = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    if iso.any():
        out[iso] = pd.to_datetime(text[iso].str[:10], format="%Y-%m-%d", errors="coerce")
    if (~iso).any():
        out[~iso] = pd.to_datetime(text[~iso], dayfirst=True, format="mixed", errors="coerce")
    return out


def clean_name(values: pd.Series) -> pd.Series:
    """Basic, reversible-in-meaning tidy-up of place names (keeps missing as missing)."""
    return (values.astype("string").str.strip().str.replace("&", " and ", regex=False)
            .str.replace(r"\s+", " ", regex=True).str.title())


def load_groundwater(source: str | Path | IO[bytes], filename: str | None = None,
                     column_map: dict[str, str] | None = None, negate_levels: bool = False,
                     sheet_name: str | int = 0) -> pd.DataFrame:
    """Load groundwater observations in canonical long form.

    Levels are depth below ground level in metres: a LARGER value means DEEPER
    water. Set `negate_levels=True` only if your source documents that it stores
    depth as negative numbers.
    """
    df = map_columns(read_table(source, filename, sheet_name), GROUNDWATER_ALIASES, column_map)
    if "gw_level_mbgl" not in df.columns:
        df = melt_wide_periods(df)
    if "obs_date" not in df.columns and {"year", "month"} <= set(df.columns):
        parts = df["year"].astype("string") + "-" + df["month"].astype("string") + "-1"
        df["obs_date"] = parts

    missing = [c for c in ("state", "district", "obs_date", "gw_level_mbgl") if c not in df.columns]
    if missing:
        raise DataLoadError(
            f"Required columns not found: {missing}. Headers present: {list(df.columns)}. "
            "Pass column_map={'canonical_name': 'your header'}.")

    df = df.copy()
    df["obs_date"] = parse_dates(df["obs_date"])
    for column in ("state", "district", "block", "station_name"):
        if column in df.columns:
            df[column] = clean_name(df[column])

    raw = df["gw_level_mbgl"]
    level = pd.to_numeric(raw, errors="coerce")
    # Keep the reason a value is unusable (e.g. "Dry", "-999") for the quality report.
    df["level_note"] = raw.astype("string").where(level.isna() & raw.notna())
    sentinel = level.isin(MISSING_SENTINELS)
    df.loc[sentinel, "level_note"] = raw[sentinel].astype("string")
    level = level.mask(sentinel, np.nan)
    df["gw_level_mbgl"] = -level if negate_levels else level

    if "station_id" not in df.columns:
        if "station_name" not in df.columns:
            raise DataLoadError("Need a station_id or station_name column to separate wells.")
        parts = df[["state", "district", "station_name"]].astype("string").fillna("?")
        df["station_id"] = parts.agg("|".join, axis=1)
    df["station_id"] = df["station_id"].astype("string")
    for column in ("latitude", "longitude"):
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    source_tag = df["data_source"].astype("string") if "data_source" in df.columns else None
    df["is_synthetic"] = False if source_tag is None else source_tag.eq(SYNTHETIC_TAG).fillna(False)
    logger.info("Loaded %d groundwater rows, %d stations", len(df), df["station_id"].nunique())
    return df.reset_index(drop=True)


def load_environment(source: str | Path | IO[bytes], filename: str | None = None,
                     column_map: dict[str, str] | None = None) -> pd.DataFrame:
    """Load district-level rainfall/temperature. Absent variables are not invented."""
    df = map_columns(read_table(source, filename), ENVIRONMENT_ALIASES, column_map)
    missing = [c for c in ("state", "district", "obs_date") if c not in df.columns]
    measures = [c for c in ("rainfall_mm", "tmax_c", "tmin_c") if c in df.columns]
    if missing or not measures:
        raise DataLoadError(f"Need state, district, obs_date and a measurement; missing={missing}.")
    df = df.copy()
    df["obs_date"] = parse_dates(df["obs_date"])
    df["state"], df["district"] = clean_name(df["state"]), clean_name(df["district"])
    for column in measures:
        values = pd.to_numeric(df[column], errors="coerce")
        df[column] = values.mask(values.isin(MISSING_SENTINELS))
    source_tag = df["data_source"].astype("string") if "data_source" in df.columns else None
    df["is_synthetic"] = False if source_tag is None else source_tag.eq(SYNTHETIC_TAG).fillna(False)
    return df.reset_index(drop=True)


def assert_not_mixed(*frames: pd.DataFrame) -> None:
    """Refuse to combine synthetic demonstration rows with real rows."""
    flags = set()
    for frame in frames:
        flags.update(bool(v) for v in frame["is_synthetic"].unique())
    if len(flags) > 1:
        raise DataLoadError("Synthetic demonstration data cannot be mixed with real data.")
