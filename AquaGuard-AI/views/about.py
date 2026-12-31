import plotly.express as px
import streamlit as st

from src.utils import app_state as S

st.title("About / Evaluation")
S.banner()
bundle = S.model()
st.markdown(f"Chronological split (70/15/15 by time): {bundle.split}. Model **selected on "
            "validation**; test rows are never used to choose.")
st.dataframe(bundle.comparison.style.format("{:.3f}"), width="stretch")
st.caption("R² is high for any model on raw levels because wells differ a lot. Compare RMSE with "
           "the Persistence and Seasonal naive baselines instead.")
st.plotly_chart(px.bar(bundle.comparison.reset_index(), x="Model", y="Test RMSE"))
for name in ("LSTM", "GRU"):
    if name in bundle.models:
        st.plotly_chart(px.line(bundle.models[name].history, title=f"{name} loss curves"))
st.markdown("""
**Stack:** pandas, scikit-learn, XGBoost, PyTorch, SHAP, spaCy, Sentence-Transformers, FAISS,
Gemini, LangGraph, Streamlit.

**Data:** India-WRIS / CGWB (levels), IMD (rainfall). **Limitations:** season-level forecasts;
district rainfall, not well-level; risk rule is analytical; no extraction data.

**Future:** aquifer and land-use features, telemetry data, spatial models, regional languages.
""")
