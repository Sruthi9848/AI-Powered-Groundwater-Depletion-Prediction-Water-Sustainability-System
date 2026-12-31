"""Recursive multi-season forecasts for one station."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.feature_engineering import make_features
from src.ml.train import Bundle, predict_delta


class PredictionError(ValueError):
    """The model cannot make a valid forecast from this history."""


def forecast(bundle: Bundle, station_id: str, horizon: int = 4, model: str | None = None,
             rainfall_scale: float = 1.0) -> pd.DataFrame:
    """Future environment = that district's past seasonal average (times `rainfall_scale`
    for scenarios; the scale also applies to recent rainfall inputs)."""
    name = model or bundle.best
    hist = bundle.panel[bundle.panel.station_id == station_id].sort_values("period").copy()
    if hist.empty:
        raise PredictionError(f"Unknown station: {station_id}")
    climate = hist.groupby("slot")[bundle.env_cols].mean() if bundle.env_cols else None
    if "rainfall_mm" in bundle.env_cols:
        hist["rainfall_mm"] *= rainfall_scale
        climate["rainfall_mm"] *= rainfall_scale
    out = []
    for step in range(1, horizon + 1):
        period = int(hist["period"].max()) + 1
        row = hist.iloc[-1].copy()
        row["period"], row["year"], row["slot"] = period, period // 4, period % 4
        row["gw_level_mbgl"] = np.nan
        for col in bundle.env_cols:
            row[col] = climate.loc[period % 4, col]
        hist = pd.concat([hist, row.to_frame().T.infer_objects()], ignore_index=True)
        numeric = ["period", "year", "slot", "gw_level_mbgl", *bundle.env_cols]
        hist[numeric] = hist[numeric].apply(pd.to_numeric)
        feats, _ = make_features(hist, bundle.env_cols)
        x = feats[feats.period == period]
        if x[bundle.features].isna().any(axis=None):
            raise PredictionError(f"{station_id}: recent history has gaps; cannot forecast.")
        level = float(x["level_lag1"].iloc[0]
                      + predict_delta(name, bundle.models[name], x, bundle.features)[0])
        hist.loc[hist.period == period, "gw_level_mbgl"] = level
        band = bundle.intervals[name] * np.sqrt(step)
        out.append({"station_id": station_id, "period": period, "year": period // 4,
                    "slot": period % 4, "step": step, "model": name, "forecast_mbgl": level,
                    "lower": level - band, "upper": level + band})
    return pd.DataFrame(out)
