import os

import numpy as np
import pytest

from config.settings import settings
from config.thresholds import RiskThresholds
from scripts.make_sample_data import main as make_sample
from src.agents.workflow import approve, build_workflow
from src.data.ingestion import load_environment, load_groundwater
from src.data.preprocessing import clean_groundwater
from src.features.feature_engineering import build_panel, make_features
from src.genai.llm import answer_question
from src.genai.report_generator import to_pdf
from src.ml.predict import PredictionError, forecast
from src.ml.risk import assess_all
from src.ml.train import chronological_split, load_bundle, train_all
from src.nlp.documents import process
from src.rag.index import VectorIndex, chunk_documents

os.environ["AQUAGUARD_OFFLINE"] = "1"


@pytest.fixture(scope="module")
def world():
    make_sample()
    raw = load_groundwater(settings.sample_dir / "SYNTHETIC_groundwater.csv")
    env = load_environment(settings.sample_dir / "SYNTHETIC_environment.csv")
    clean, _ = clean_groundwater(raw)
    bundle = train_all(clean, env, deep=True, epochs=5)
    doc = settings.sample_dir / "documents" / "SYNTHETIC_demo_water_note.txt"
    processed = process(doc.name, doc.read_bytes(), ["Example Area 4"])
    index = VectorIndex(chunk_documents([processed], 40, 10), use_embeddings=False)
    return raw, clean, env, bundle, processed, index


def test_no_leakage(world):
    _, clean, env, bundle, *_ = world
    panel, cols = build_panel(clean, env)
    a, features = make_features(panel, cols)
    changed = panel.copy()
    last = changed.period.max()
    changed.loc[changed.period == last, ["gw_level_mbgl", "rainfall_mm"]] = 999.0
    b, _ = make_features(changed, cols)
    np.testing.assert_allclose(a[features], b[features])
    train, val, test = chronological_split(a.dropna(subset=features))
    assert train.period.max() < val.period.min() <= val.period.max() < test.period.min()


def test_forecast_and_saved_model(world, tmp_path):
    bundle = world[3]
    out = forecast(bundle, "WELL-00", 4)
    assert len(out) == 4 and np.isfinite(out.forecast_mbgl).all()
    loaded = load_bundle(bundle.save(tmp_path / "b.joblib"))
    np.testing.assert_allclose(forecast(loaded, "WELL-00", 4).forecast_mbgl, out.forecast_mbgl)
    for name in bundle.models:
        assert len(forecast(bundle, "WELL-00", 2, name)) == 2
    with pytest.raises(PredictionError):
        forecast(bundle, "nope")


def test_risk_direction(world):
    risk = assess_all(world[3].panel, RiskThresholds()).set_index("district")
    assert risk.loc["Example Area 4"].slope_m_per_year.median() > \
        risk.loc["Example Area 1"].slope_m_per_year.median()


def test_documents_and_retrieval(world):
    processed, index = world[4], world[5]
    assert "Example Area 4" in processed["entities"]["DISTRICT"]
    assert "20 mbgl" in processed["entities"]["MEASUREMENT"]
    hits = index.search("check dams recharge")
    assert hits and hits[0]["page"] == 1
    nothing = index.search("cricket tournament football")
    assert answer_question("?", nothing)["mode"] == "insufficient evidence"


def test_agents_approval_and_report(world):
    raw, _, _, bundle, _, index = world
    app = build_workflow(raw, bundle, index)
    cfg = {"configurable": {"thread_id": "t"}}
    paused = app.invoke({"station_id": "WELL-30", "request": "conservation", "horizon": 2,
                         "errors": [], "trace": []}, cfg)
    assert "__interrupt__" in paused and len(paused["trace"]) == 6
    done = approve(app, cfg, True, "Tester")
    assert done["approval"] == "APPROVED by Tester" and "APPROVED" in done["report_html"]
    assert to_pdf(done).startswith(b"%PDF")
    bad = app.invoke({"station_id": "nope", "errors": [], "trace": []},
                     {"configurable": {"thread_id": "bad"}})
    assert bad["errors"] and "prediction" not in bad
