"""SHAP on a tree model. Values explain the model, not physical causes."""
from __future__ import annotations

import pandas as pd
import shap

from src.features.feature_engineering import make_features
from src.ml.train import Bundle

LABELS = {"level_lag": "Groundwater level", "rainfall_mm_lag": "Rainfall",
          "tmax_c_lag": "Max temperature", "tmin_c_lag": "Min temperature"}


def readable(feature: str) -> str:
    for prefix, label in LABELS.items():
        if feature.startswith(prefix):
            return f"{label}, {feature[len(prefix):]} season(s) earlier"
    return feature.replace("_", " ").capitalize()


def tree_model_name(bundle: Bundle) -> str:
    """The selected model if it is a tree, else the better tree model."""
    trees = ["Random Forest", "XGBoost"]
    if bundle.best in trees:
        return bundle.best
    return bundle.comparison.loc[trees, "Val RMSE"].idxmin()


def shap_values(bundle: Bundle, x: pd.DataFrame):
    explainer = shap.TreeExplainer(bundle.models[tree_model_name(bundle)])
    return explainer(x[bundle.features])


def importance(bundle: Bundle) -> pd.DataFrame:
    values = shap_values(bundle, bundle.train_rows).values
    return (pd.DataFrame({"feature": [readable(c) for c in bundle.features],
                          "mean_abs_shap": abs(values).mean(0)})
            .sort_values("mean_abs_shap", ascending=False))


def explain_next(bundle: Bundle, station_id: str, top: int = 5) -> dict:
    """Why the model predicts its next seasonal change for this station."""
    hist = bundle.panel[bundle.panel.station_id == station_id].sort_values("period")
    row = hist.iloc[-1].copy()
    row["period"] += 1
    row["year"], row["slot"] = row["period"] // 4, row["period"] % 4
    hist = pd.concat([hist, row.to_frame().T.infer_objects()], ignore_index=True)
    for col in ("period", "year", "slot", "gw_level_mbgl", *bundle.env_cols):
        hist[col] = pd.to_numeric(hist[col])
    feats, _ = make_features(hist, bundle.env_cols)
    x = feats.tail(1)
    if x[bundle.features].isna().any(axis=None):
        return {"model": tree_model_name(bundle), "drivers": [], "text": "Recent gaps: no explanation."}
    values = shap_values(bundle, x)
    pairs = sorted(zip(bundle.features, values.values[0]), key=lambda p: -abs(p[1]))[:top]
    drivers = [{"feature": readable(f), "effect_m": float(v)} for f, v in pairs]
    text = "; ".join(f"{d['feature']} pushes depth {'down (deeper)' if d['effect_m'] > 0 else 'up (shallower)'} "
                     f"by {abs(d['effect_m']):.2f} m" for d in drivers[:3])
    return {"model": tree_model_name(bundle), "drivers": drivers, "text": text + "."}
