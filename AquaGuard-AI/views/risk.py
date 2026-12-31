import plotly.express as px
import streamlit as st

from config.thresholds import COLORS, RiskThresholds
from src.ml.risk import assess_all, district_summary
from src.utils import app_state as S

st.title("Risk Analysis")
S.banner()
bundle = S.model()
base = RiskThresholds()
with st.sidebar:
    st.caption("Thresholds (deepening, m/year). Analytical, not official CGWB categories.")
    moderate = st.number_input("Moderate above", value=base.moderate_slope, step=0.05)
    high = st.number_input("High above", value=base.high_slope, step=0.05)
    critical = st.number_input("Critical above", value=base.critical_slope, step=0.05)
    deep = st.number_input("Deep well (m)", value=base.deep_level_m, step=1.0)
if not moderate <= high <= critical:
    st.error("Thresholds must be in increasing order.")
    st.stop()
t = RiskThresholds(moderate, high, critical, deep)
risk = assess_all(bundle.panel, t)
st.plotly_chart(px.histogram(risk, x="district", color="risk", color_discrete_map=COLORS,
                             title="Risk distribution"))
st.subheader("High-risk locations")
st.dataframe(risk[risk.risk.isin(["High", "Critical"])].sort_values(
    "slope_m_per_year", ascending=False), width="stretch")
st.subheader("District summary")
st.dataframe(district_summary(risk), width="stretch")
years = sorted(bundle.panel.year.unique())
history = []
for year in years[t.trend_years - 1:]:
    snap = assess_all(bundle.panel[bundle.panel.year <= year], t)
    history += [{"year": year, "risk": r, "stations": n} for r, n in snap.risk.value_counts().items()]
st.plotly_chart(px.bar(history, x="year", y="stations", color="risk", color_discrete_map=COLORS,
                       title="Risk over time"))
located = risk.dropna(subset=["latitude", "longitude"])
if len(located):
    st.plotly_chart(px.scatter_map(located, lat="latitude", lon="longitude", color="risk",
                                   color_discrete_map=COLORS, hover_name="station_id", zoom=5))
else:
    st.info("No coordinates in this dataset, so no map is drawn.")
st.download_button("Download risk table", risk.to_csv(index=False), "risk.csv")
