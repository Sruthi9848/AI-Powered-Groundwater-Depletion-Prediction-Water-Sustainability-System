import plotly.express as px
import streamlit as st

from src.data.ingestion import DataLoadError, assert_not_mixed, load_environment, load_groundwater
from src.data.preprocessing import SEASONS, clean_groundwater, seasonal_environment
from src.data.validation import validate_groundwater
from src.utils import app_state as S

st.title("Data Explorer")
with st.expander("Upload your own data (CSV or Excel)"):
    gw_file = st.file_uploader("Groundwater file", type=["csv", "xlsx", "xls"])
    env_file = st.file_uploader("Rainfall / temperature file (optional)", type=["csv", "xlsx", "xls"])
    negate = st.checkbox("My source stores depth as negative numbers")
    if st.button("Use these files", disabled=gw_file is None):
        try:
            gw = load_groundwater(gw_file, gw_file.name, negate_levels=negate)
            env = load_environment(env_file, env_file.name) if env_file else None
            if env is not None:
                assert_not_mixed(gw, env)
            st.session_state.raw, st.session_state.env = gw, env
            st.session_state.pop("docs", None)
            st.success("Loaded. Models will retrain on this data.")
        except (DataLoadError, ValueError) as exc:
            st.error(str(exc))

raw, env = S.data()
S.banner()
report = validate_groundwater(raw)
c = st.columns(4)
for col, (label, value) in zip(c, [("Rows", report.rows), ("Stations", report.stations),
                                   ("Districts", report.districts),
                                   ("Duplicates", report.exact_duplicates)]):
    col.metric(label, value)
for message in report.errors:
    st.error(message)
for message in report.warnings:
    st.warning(message)
st.dataframe(raw.head(100), width="stretch")
st.plotly_chart(px.bar(raw.isna().mean().mul(100).rename("% missing"), title="Missing values"))
st.dataframe(raw.describe().T, width="stretch")

clean, log = clean_groundwater(raw)
st.caption(f"Cleaning log: {log}")
clean["season"] = clean["slot"].map(dict(enumerate(SEASONS)))
trend = clean.groupby(["district", "obs_date"], as_index=False).gw_level_mbgl.median()
fig = px.line(trend, x="obs_date", y="gw_level_mbgl", color="district",
              title="Median depth by district (axis reversed: lower on chart = deeper)")
fig.update_yaxes(autorange="reversed")
st.plotly_chart(fig)
st.plotly_chart(px.box(clean, x="season", y="gw_level_mbgl", color="district",
                       category_orders={"season": list(SEASONS)}, title="Seasonal variation"))
st.dataframe(clean.groupby(["state", "district"]).gw_level_mbgl.describe(), width="stretch")
if env is not None:
    joined = clean.merge(seasonal_environment(env), on=["state", "district", "period"])
    joined["level_change"] = joined.groupby("station_id").gw_level_mbgl.diff()
    if "rainfall_mm" in joined and len(joined):
        st.plotly_chart(px.scatter(joined.dropna(subset=["level_change"]), x="rainfall_mm",
                                   y="level_change", color="district",
                                   title="Season rainfall vs change in depth"))
    cols = [c for c in ("gw_level_mbgl", "level_change", "rainfall_mm", "tmax_c", "tmin_c")
            if c in joined]
    st.plotly_chart(px.imshow(joined[cols].corr(), text_auto=".2f", color_continuous_scale="RdBu_r",
                              zmin=-1, zmax=1, title="Correlation"))
