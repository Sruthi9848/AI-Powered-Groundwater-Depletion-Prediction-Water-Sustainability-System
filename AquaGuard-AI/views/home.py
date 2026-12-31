import streamlit as st

from config.thresholds import RiskThresholds
from src.ml.risk import assess_all
from src.utils import app_state as S

st.title("AquaGuard AI")
st.subheader("Intelligent Groundwater Monitoring and Sustainability Platform")
S.banner()
bundle = S.model()
risk = assess_all(bundle.panel, RiskThresholds())
c = st.columns(4)
c[0].metric("Monitoring stations", len(risk))
c[1].metric("High / Critical", int(risk.risk.isin(["High", "Critical"]).sum()))
c[2].metric("Selected model", bundle.best)
c[3].metric("Test RMSE (m)", f"{bundle.comparison.loc[bundle.best, 'Test RMSE']:.2f}")
st.markdown("""
**Problem.** Monitoring records show what has happened. Planners need to know which wells are
likely to decline, why, and what to do about it.

**Flow:** Data → ML / Deep Learning forecast → Risk rule → SHAP explanation → Report retrieval
(NLP + RAG) → Agent recommendations → **Human approval** → Report
""")
st.info("Every output is labelled: measured data · model prediction · retrieved fact · "
        "AI or rule-based suggestion.")
