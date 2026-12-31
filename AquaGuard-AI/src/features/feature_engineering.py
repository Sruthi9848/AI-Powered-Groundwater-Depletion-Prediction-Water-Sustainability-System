"""Leakage-free features: everything used for period t is known at period t-1."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.preprocessing import seasonal_environment

WINDOW = 8  # seasons of history (2 years)
ENV_COLS = ("rainfall_mm", "tmax_c", "tmin_c")


def build_panel(gw: pd.DataFrame, env: pd.DataFrame | None) -> tuple[pd.DataFrame, list[str]]:
    """Regular station x season grid (gaps stay NaN) with district environment joined."""
    frames = []
    for sid, g in gw.groupby("station_id"):
        full = g.set_index("period").reindex(range(g["period"].min(), g["period"].max() + 1))
        for col in ("station_id", "station_name", "state", "district", "block", "latitude", "longitude"):
            if col in g:
                full[col] = g[col].iloc[0]
        frames.append(full.rename_axis("period").reset_index())
    panel = pd.concat(frames, ignore_index=True)
    panel["year"], panel["slot"] = panel["period"] // 4, panel["period"] % 4
    used: list[str] = []
    if env is not None:
        seasonal = seasonal_environment(env)
        panel = panel.merge(seasonal, on=["state", "district", "period"], how="left")
        # Only variables that actually matched are used.
        used = [c for c in ENV_COLS if c in panel and panel[c].notna().mean() > 0.6]
    return panel, used


def make_features(panel: pd.DataFrame, env_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Target is the change from the previous season (`delta`)."""
    p = panel.sort_values(["station_id", "period"]).copy()
    g = p.groupby("station_id")
    cols = {f"level_lag{k}": g["gw_level_mbgl"].shift(k) for k in range(1, WINDOW + 1)}
    for env in env_cols:
        cols.update({f"{env}_lag{k}": g[env].shift(k) for k in range(1, WINDOW + 1)})
    f = pd.concat([p, pd.DataFrame(cols, index=p.index)], axis=1)
    f["roll_mean_4"] = f[[f"level_lag{k}" for k in range(1, 5)]].mean(axis=1)
    f["change_last"] = f["level_lag1"] - f["level_lag2"]
    f["change_same_season_last_year"] = f["level_lag4"] - f["level_lag5"]
    f["season_sin"] = np.sin(2 * np.pi * f["slot"] / 4)
    f["season_cos"] = np.cos(2 * np.pi * f["slot"] / 4)
    f["delta"] = f["gw_level_mbgl"] - f["level_lag1"]
    features = [*cols, "roll_mean_4", "change_last", "change_same_season_last_year",
                "season_sin", "season_cos", "year"]
    return f, features


def supervised(f: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    return f.dropna(subset=[*features, "delta"]).reset_index(drop=True)
