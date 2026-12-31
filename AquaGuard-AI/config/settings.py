"""Central settings: paths, seeds, schema and environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

# Canonical column name -> accepted header spellings (compared after normalising
# to lowercase letters and digits only). Add your file's headers here.
GROUNDWATER_ALIASES: dict[str, tuple[str, ...]] = {
    "station_id": ("station_id", "station code", "well id", "well code", "wlcode"),
    "station_name": ("station_name", "station", "site name", "village", "well name", "location"),
    "state": ("state", "state name", "state ut"),
    "district": ("district", "district name"),
    "block": ("block", "tehsil", "mandal", "taluk", "block name"),
    "latitude": ("latitude", "lat"),
    "longitude": ("longitude", "long", "lon"),
    "obs_date": ("obs_date", "date", "data time", "observation date", "date of observation"),
    "year": ("year",),
    "month": ("month",),
    "gw_level_mbgl": ("gw_level_mbgl", "water level mbgl", "depth to water level",
                      "depth to water level mbgl", "dtwl", "wl mbgl"),
}

ENVIRONMENT_ALIASES: dict[str, tuple[str, ...]] = {
    "state": ("state", "state name"),
    "district": ("district", "district name"),
    "obs_date": ("obs_date", "date"),
    "rainfall_mm": ("rainfall_mm", "rainfall", "rain mm"),
    "tmax_c": ("tmax_c", "tmax", "max temp"),
    "tmin_c": ("tmin_c", "tmin", "min temp"),
}

SYNTHETIC_TAG = "SYNTHETIC_DEMO"
MISSING_SENTINELS = (-9999.0, -999.0, -1000.0, 999.0, 9999.0)


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Secrets come only from environment variables."""

    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    sample_dir: Path = PROJECT_ROOT / "data" / "sample"
    model_dir: Path = PROJECT_ROOT / "models" / "saved_models"
    random_seed: int = 42
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    gemini_api_key: str | None = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY") or None, repr=False)
    gemini_model: str | None = field(default_factory=lambda: os.getenv("GEMINI_MODEL") or None)


settings = Settings()
