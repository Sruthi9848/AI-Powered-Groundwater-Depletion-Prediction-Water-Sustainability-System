"""Session state shared by the dashboard pages."""
from __future__ import annotations

import streamlit as st

from config.settings import settings
from src.data.ingestion import load_environment, load_groundwater
from src.data.preprocessing import clean_groundwater
from src.ml.train import train_all
from src.nlp.documents import process
from src.rag.index import VectorIndex, chunk_documents


@st.cache_data(show_spinner="Loading data...")
def sample_data():
    real = settings.processed_dir / "real_groundwater.csv"
    if real.exists():  # written by scripts/shrink_telangana.py
        return load_groundwater(real), None
    gw_path = settings.sample_dir / "SYNTHETIC_groundwater.csv"
    if not gw_path.exists():
        from scripts.make_sample_data import main
        main()
    return (load_groundwater(gw_path),
            load_environment(settings.sample_dir / "SYNTHETIC_environment.csv"))


@st.cache_resource(show_spinner="Training and comparing all models (about a minute)...")
def trained(raw, env):
    clean, log = clean_groundwater(raw)
    return train_all(clean, env), log


def data():
    if "raw" not in st.session_state:
        st.session_state.raw, st.session_state.env = sample_data()
    return st.session_state.raw, st.session_state.env


def model():
    """Trained on whatever data is active; stops the page with a clear message on failure."""
    try:
        return trained(*data())[0]
    except ValueError as exc:
        st.error(str(exc))
        st.stop()


def banner():
    if data()[0]["is_synthetic"].any():
        st.warning("**SYNTHETIC demonstration data.** These numbers test the software; they are "
                   "not real groundwater measurements. Upload real data in Data Explorer.")


def documents() -> list[dict]:
    if "docs" not in st.session_state:
        folder = settings.sample_dir / "documents"
        st.session_state.docs = [process(p.name, p.read_bytes(), districts())
                                 for p in folder.glob("*.txt")]
    return st.session_state.docs


def districts() -> list[str]:
    return sorted(data()[0]["district"].dropna().unique())


@st.cache_resource(show_spinner="Indexing documents...")
def _index(chunks_key: tuple, _docs: list, size: int, overlap: int):
    return VectorIndex(chunk_documents(_docs, size, overlap))


def index(size: int = 120, overlap: int = 30):
    docs = documents()
    if not docs:
        return None
    key = tuple((d["name"], len(d["pages"]), hash(tuple(d["pages"]))) for d in docs)
    return _index(key, docs, size, overlap)


def station_picker(bundle, label="Station") -> str:
    meta = bundle.panel.groupby("station_id")[["district"]].first()
    names = sorted(meta.district.unique())
    chosen = st.selectbox("District", names)
    return st.selectbox(label, sorted(meta[meta.district == chosen].index))
