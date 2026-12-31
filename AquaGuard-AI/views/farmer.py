"""Simple page for farmers: district in, plain-language answer out."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import PROJECT_ROOT
from config.thresholds import COLORS
from src.ml.predict import PredictionError, forecast
from src.ml.risk import assess_station
from src.utils import app_state as S

# One forecast step is one monitoring season, so periods are approximate.
PERIODS = {"Next 3 months (about)": 1, "Next 6 months (about)": 2, "Next 1 year": 4}
MONTH = ("Jan", "May", "Aug", "Nov")
ADVICE = {
    "Low": ["Keep checking the water level every season.", "Avoid wasting water."],
    "Moderate": ["Consider rainwater harvesting.", "Avoid unnecessary groundwater use."],
    "High": ["Consider rainwater harvesting and farm ponds.",
             "Use drip or sprinkler irrigation if possible.",
             "Ask your local groundwater office before drilling a new borewell."],
    "Critical": ["Talk to your local groundwater or agriculture office soon.",
                 "Think about crops that need less water.",
                 "Avoid new borewells until an expert checks the area."],
    "Insufficient data": ["Not enough records to advise. Ask your local groundwater office."],
}


def label(period: int) -> str:
    return f"{MONTH[period % 4]} {period // 4}"


def choose(column, label: str, data: pd.DataFrame, name: str, everything: str | None = None):
    """A dropdown that narrows the data. `everything` adds an "All ..." option."""
    values = sorted(data[name].dropna().unique()) if name in data else []
    options = ([everything] if everything else []) + values
    picked = column.selectbox(label, options)
    return data if picked == everything else data[data[name] == picked], picked


def hero() -> None:
    """Uses your own photo (assets/hero.jpg or .png) if present, else the drawing."""
    for name in ("hero.jpg", "hero.png", "hero.svg"):
        path: Path = PROJECT_ROOT / "assets" / name
        if path.exists():
            st.image(path.read_text() if path.suffix == ".svg" else str(path), width="stretch")
            return


example = bool(S.data()[0]["is_synthetic"].any())
bundle = S.model()
panel = bundle.panel

with st.container(border=True):
    title, badge = st.columns([4, 1])
    title.markdown("### 💧 AquaGuard AI")
    if example:
        badge.markdown(":orange-background[Example data only]")
    st.header("Know Your Groundwater Status")
    hero()
    a, b = st.columns(2)
    area, state = choose(a, "State", panel, "state")
    area, district = choose(b, "District", area, "district")
    c, d = st.columns(2)
    area, town = choose(c, "Town / Mandal", area, "block", "All towns")
    area, place = choose(d, "Place / Village", area, "station_name", "All places")
    choice = st.radio("Prediction period", list(PERIODS), horizontal=True)
    clicked = st.button("Analyze Groundwater", type="primary", width="stretch")

if clicked:
    measured = area.dropna(subset=["gw_level_mbgl"])
    # Use only wells that have a reading in the area's latest season.
    newest = int(measured.period.max())
    futures, used = [], []
    for station in measured[measured.period == newest].station_id:
        try:
            futures.append(forecast(bundle, station, PERIODS[choice]))
            used.append(station)
        except PredictionError:
            pass
    if not futures:
        st.error("Not enough recent records here to make a prediction.")
        st.stop()
    history = (measured[measured.station_id.isin(used)]
               .groupby(["period", "year", "slot"], as_index=False).gw_level_mbgl.median())
    future = pd.concat(futures).groupby("period", as_index=False).forecast_mbgl.median()
    risk = assess_station(history)
    slope = risk["slope_m_per_year"]
    if pd.isna(slope):
        trend = "Not enough data"
    elif slope > 0.05:
        trend = "Declining"
    elif slope < -0.05:
        trend = "Improving"
    else:
        trend = "Steady"
    last, end = float(history.gw_level_mbgl.iloc[-1]), future.iloc[-1]
    name = next((x for x in (place, town) if x not in ("All places", "All towns")), district)

    with st.container(border=True):
        st.subheader(f"Groundwater Analysis – {name}")
        if example:
            st.markdown(":orange-background[Example results, not real measurements]")
        a, b = st.columns(2)
        a.metric("Latest recorded depth", f"{last:.1f} m", help=f"Reading of {label(newest)}")
        b.metric("Predicted depth", f"{end.forecast_mbgl:.1f} m", help=label(int(end.period)))
        a.metric("Groundwater risk", risk["risk"])
        b.metric("Trend", trend)
        st.caption(f"From {len(used)} well(s). Last reading {label(newest)}; "
                   f"prediction is for {label(int(end.period))}. Levels also rise and fall with the season; "
                   "Trend compares the same season across years.")

        st.markdown("#### Groundwater trend")
        yearly = history.groupby("year").gw_level_mbgl.mean().tail(4)
        years = [str(int(y)) for y in yearly.index]
        ahead = f"Prediction ({label(int(end.period))})"
        fig = go.Figure()
        fig.add_scatter(x=years, y=yearly.values, name="Recorded (yearly average)",
                        mode="lines+markers")
        fig.add_scatter(x=[years[-1], ahead], y=[yearly.values[-1], end.forecast_mbgl],
                        name="Predicted", mode="lines+markers", line_dash="dash")
        fig.update_xaxes(type="category")
        fig.update_yaxes(ticksuffix=" m")
        fig.update_layout(legend_orientation="h", height=340, margin=dict(t=10))
        st.plotly_chart(fig)
        st.caption("Depth below ground: a line going UP means water is getting deeper.")

        st.markdown("#### AI Recommendation")
        for item in ADVICE[risk["risk"]]:
            st.markdown(f"- {item}")
        st.caption("Deeper water level (more metres below ground) generally means groundwater is "
                   "harder to reach. Your own well may differ.")
