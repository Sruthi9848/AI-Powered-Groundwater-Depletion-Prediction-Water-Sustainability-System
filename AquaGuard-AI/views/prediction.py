import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data.preprocessing import SEASONS
from src.ml.predict import PredictionError, forecast
from src.utils import app_state as S

st.title("Groundwater Prediction")
S.banner()
bundle = S.model()
station = S.station_picker(bundle)
names = list(bundle.models)
model = st.selectbox("Model", names, index=names.index(bundle.best))
horizon = st.slider("Seasons ahead", 1, 4, 4, help="Uncertainty grows with every step.")
scale = st.slider("What-if rainfall (% of normal)", 50, 150, 100, 10,
                  help="Shows model sensitivity, not proven cause and effect.") / 100
hist = bundle.panel[bundle.panel.station_id == station]
try:
    fc = forecast(bundle, station, horizon, model, scale)
except PredictionError as exc:
    st.error(str(exc))
    st.stop()


def date(df):
    return [f"{y}-{(1, 5, 8, 11)[int(s)]:02d}-01" for y, s in zip(df.year, df.slot)]


fig = go.Figure()
fig.add_scatter(x=date(hist), y=hist.gw_level_mbgl, name="Measured")
fig.add_scatter(x=date(fc), y=fc.upper, line_width=0, showlegend=False)
fig.add_scatter(x=date(fc), y=fc.lower, line_width=0, fill="tonexty", name="Uncertainty band")
fig.add_scatter(x=date(fc), y=fc.forecast_mbgl, name="Forecast", mode="lines+markers")
fig.update_yaxes(autorange="reversed", title="Depth (m bgl)")
st.plotly_chart(fig)
fc.insert(3, "season", [SEASONS[s] for s in fc.slot])
st.dataframe(fc.drop(columns=["period", "slot"]), width="stretch")
st.download_button("Download predictions", fc.to_csv(index=False), f"forecast_{station}.csv")

st.subheader("Actual vs predicted (unseen test period, one season ahead)")
test = bundle.test_predictions
one = test[test.station_id == station]
if len(one):
    st.plotly_chart(px.line(x=date(one), y=[one.gw_level_mbgl, one[model]]).for_each_trace(
        lambda t: t.update(name={"wide_variable_0": "Actual", "wide_variable_1": "Predicted"}[t.name])))
st.subheader("Residual analysis (all test rows)")
resid = test.gw_level_mbgl - test[model]
a, b = st.columns(2)
a.plotly_chart(px.histogram(x=resid, labels={"x": "Error (m)"}))
b.plotly_chart(px.scatter(x=test[model], y=resid, labels={"x": "Predicted", "y": "Error (m)"}))
st.dataframe(test.assign(abs_error=resid.abs()).groupby("district").abs_error.mean())
