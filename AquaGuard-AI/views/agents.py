import uuid

import streamlit as st

from src.agents.workflow import approve, build_workflow
from src.genai.report_generator import to_pdf
from src.utils import app_state as S

st.title("Agentic AI Analysis")
S.banner()
bundle = S.model()
station = S.station_picker(bundle)
request = st.text_input("Analysis request", "Assess depletion risk and suggest conservation actions")
if st.button("Run agents", type="primary"):
    app = build_workflow(S.data()[0], bundle, S.index())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    with st.status("Running agents...", expanded=True) as status:
        start = {"station_id": station, "request": request, "horizon": 4, "errors": [], "trace": []}
        for update in app.stream(start, config, stream_mode="updates"):
            for node, out in update.items():
                if node != "__interrupt__":
                    for line in out.get("trace", []):
                        st.write(line)
        status.update(label="Agents finished", state="complete")
    st.session_state.run = (app, config, station)

if "run" in st.session_state:
    app, config, ran = st.session_state.run
    snapshot = app.get_state(config)
    state = snapshot.values
    st.caption(f"Results for {ran}")
    for message in state.get("errors", []):
        st.error(message)
    for key, title in [("quality", "Data Analyst"), ("prediction", "Prediction"),
                       ("risk", "Risk Assessment"), ("evidence", "Research"),
                       ("recommendation", "Recommendation")]:
        if key in state:
            with st.expander(f"{title} Agent output"):
                st.json(state[key])
    if snapshot.next:
        st.subheader("Human approval required")
        for action in state["recommendation"]["actions"]:
            st.markdown(f"- {action}")
        reviewer = st.text_input("Reviewer name")
        a, r = st.columns(2)
        for column, label, ok in [(a, "Approve", True), (r, "Reject", False)]:
            if column.button(label, disabled=not reviewer):
                approve(app, config, ok, reviewer)
                st.rerun()
    elif "approval" in state:
        st.info(state["approval"])
    if "report_html" in state:
        a, b = st.columns(2)
        a.download_button("Download HTML report", state["report_html"], "aquaguard_report.html")
        b.download_button("Download PDF report", to_pdf(state), "aquaguard_report.pdf")
