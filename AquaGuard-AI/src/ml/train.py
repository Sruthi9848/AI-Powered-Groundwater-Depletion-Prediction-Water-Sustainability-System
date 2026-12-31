"""Train and compare all models on identical, chronologically split rows."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from config.settings import settings
from src.dl.networks import SequenceModel
from src.features.feature_engineering import WINDOW, build_panel, make_features, supervised
from src.ml.evaluation import metrics

MIN_ROWS = 100


@dataclass
class Bundle:
    """Everything needed for inference."""

    models: dict
    features: list[str]
    env_cols: list[str]
    best: str
    comparison: pd.DataFrame
    test_predictions: pd.DataFrame
    intervals: dict[str, float]
    panel: pd.DataFrame
    train_rows: pd.DataFrame
    split: dict

    def save(self, path: Path | None = None) -> Path:
        path = path or settings.model_dir / "bundle.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path


def load_bundle(path: Path | None = None) -> Bundle:
    """Only load files you created yourself (joblib can execute code)."""
    return joblib.load(path or settings.model_dir / "bundle.joblib")


def predict_delta(name: str, model, f: pd.DataFrame, features: list[str]) -> np.ndarray:
    if name == "Persistence":
        return np.zeros(len(f))
    if name == "Seasonal naive":
        return (f["level_lag4"] - f["level_lag1"]).to_numpy()  # same season last year
    if name in ("LSTM", "GRU"):
        return model.predict(f)
    return model.predict(f[features])


def chronological_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """70/15/15 by time, so no future season is ever used for training."""
    periods = np.sort(data["period"].unique())
    a, b = periods[int(len(periods) * 0.70)], periods[int(len(periods) * 0.85)]
    return (data[data.period < a], data[(data.period >= a) & (data.period < b)],
            data[data.period >= b])


def train_all(gw: pd.DataFrame, env: pd.DataFrame | None = None,
              deep: bool = True, epochs: int = 200) -> Bundle:
    panel, env_cols = build_panel(gw, env)
    feats, features = make_features(panel, env_cols)
    data = supervised(feats, features)
    if len(data) < MIN_ROWS:
        raise ValueError(f"Only {len(data)} usable rows (need {MIN_ROWS}). Each station needs "
                         f"more than {WINDOW} consecutive seasons.")
    train, val, test = chronological_split(data)
    seed = settings.random_seed
    models: dict = {"Persistence": None, "Seasonal naive": None}
    models["Linear Regression"] = make_pipeline(StandardScaler(), LinearRegression()).fit(
        train[features], train["delta"])
    models["Random Forest"] = RandomForestRegressor(
        n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=-1).fit(
        train[features], train["delta"])
    models["XGBoost"] = XGBRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
        colsample_bytree=0.8, random_state=seed, n_jobs=2).fit(train[features], train["delta"])
    if deep:
        for kind in ("LSTM", "GRU"):
            models[kind] = SequenceModel(kind, env_cols, seed, epochs).fit(train, val)

    rows, intervals = [], {}
    preds = test[["station_id", "district", "period", "year", "slot", "gw_level_mbgl"]].copy()
    for name, model in models.items():
        v = val["level_lag1"] + predict_delta(name, model, val, features)
        t = test["level_lag1"] + predict_delta(name, model, test, features)
        # 90th percentile of validation error gives the uncertainty band.
        intervals[name] = float(np.quantile(np.abs(val["gw_level_mbgl"] - v), 0.90))
        preds[name] = t
        m = metrics(test["gw_level_mbgl"], t)
        rows.append({"Model": name, "Val RMSE": metrics(val["gw_level_mbgl"], v)["RMSE"],
                     **{f"Test {k}": x for k, x in m.items()},
                     "Band coverage": float((np.abs(test["gw_level_mbgl"] - t)
                                             <= intervals[name]).mean())})
    table = pd.DataFrame(rows).set_index("Model")
    learned = table.drop(index=["Persistence", "Seasonal naive"])
    best = learned["Val RMSE"].idxmin()  # chosen on validation, never on test
    split = {"train_rows": len(train), "validation_rows": len(val), "test_rows": len(test)}
    return Bundle(models, features, env_cols, best, table, preds, intervals, panel, train, split)
