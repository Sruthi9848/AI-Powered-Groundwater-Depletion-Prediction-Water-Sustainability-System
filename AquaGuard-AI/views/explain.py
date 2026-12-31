import plotly.express as px
import streamlit as st

from src.explainability.shap_analysis import (explain_next, importance, readable, shap_values,
                                              tree_model_name)
from src.utils import app_state as S

st.title("Explainable AI")
S.banner()
bundle = S.model()
name = tree_model_name(bundle)
st.caption(f"SHAP explains **{name}** (selected forecasting model: {bundle.best}). "
           "Values show what the model used, not proven physical causes.")
imp = importance(bundle).head(12)
st.plotly_chart(px.bar(imp[::-1], x="mean_abs_shap", y="feature", orientation="h",
                       title="Feature importance (mean |SHAP|, metres)"))
st.subheader("SHAP summary")
import matplotlib.pyplot as plt
import shap

sample = bundle.train_rows.sample(min(300, len(bundle.train_rows)), random_state=42)
values = shap_values(bundle, sample)
values.feature_names = [readable(f) for f in bundle.features]
fig = plt.figure()
shap.summary_plot(values, show=False, max_display=12)
st.pyplot(fig)
plt.close(fig)
st.subheader("Why this station's next forecast?")
station = S.station_picker(bundle)
why = explain_next(bundle, station)
st.success(why["text"])
if why["drivers"]:
    st.plotly_chart(px.bar(why["drivers"][::-1], x="effect_m", y="feature", orientation="h",
                           title="Positive = deeper water"))
