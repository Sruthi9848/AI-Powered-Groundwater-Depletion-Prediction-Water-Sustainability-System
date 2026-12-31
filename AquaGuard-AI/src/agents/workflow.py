"""Six agents on LangGraph. Each node calls real tools and passes structured output on."""
from __future__ import annotations

from typing import Callable

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from config.thresholds import RiskThresholds
from src.agents.state import AgentState, PredictionOut, RecommendationOut, RiskOut
from src.data.preprocessing import SEASONS
from src.data.validation import validate_groundwater
from src.explainability.shap_analysis import explain_next
from src.genai import llm
from src.genai.report_generator import to_html
from src.ml.predict import forecast
from src.ml.risk import assess_all
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

# Fallback actions by risk level, used when no LLM is configured.
PLAYBOOK = {
    "Low": ["Continue seasonal monitoring.", "Maintain existing recharge structures."],
    "Moderate": ["Promote rooftop and farm rainwater harvesting.",
                 "Review the trend again after the next post-monsoon reading."],
    "High": ["Prioritise artificial recharge (check dams, percolation tanks) where hydrogeology allows.",
             "Encourage drip/sprinkler irrigation and less water-intensive crops.",
             "Increase monitoring frequency."],
    "Critical": ["Field-verify the trend urgently with the groundwater department.",
                 "Plan demand management for irrigation and review new borewells.",
                 "Prioritise recharge works with community water budgeting."],
    "Insufficient data": ["Collect more observations before acting."],
}


def node(name: str, fn: Callable[[AgentState], dict]) -> Callable[[AgentState], dict]:
    """Add tracing and turn failures into state errors."""
    def run(state: AgentState) -> dict:
        try:
            out = fn(state)
        except Exception as exc:
            logger.exception("%s failed", name)
            return {"errors": [f"{name}: {exc}"], "trace": [f"{name}: FAILED"]}
        return {**out, "trace": [f"{name}: done"]}
    return run


def build_workflow(data, bundle, index=None, thresholds: RiskThresholds = RiskThresholds()):
    """`data` is the loaded (uncleaned) frame; `index` is a VectorIndex or None."""

    def analyst(state):
        report = validate_groundwater(data)
        errors = list(report.errors)
        if state["station_id"] not in set(bundle.panel.station_id):
            errors.append(f"Station {state['station_id']} is not in the trained data.")
        return {"quality": report.model_dump(), "errors": errors}

    def predictor(state):
        fc = forecast(bundle, state["station_id"], state.get("horizon", 4))
        why = explain_next(bundle, state["station_id"])
        values = [{**r, "label": f"{SEASONS[r['slot']]} {r['year']}"} for r in fc.to_dict("records")]
        return {"prediction": PredictionOut(
            station_id=state["station_id"], model=fc.model.iloc[0], values=values,
            explained_by=why["model"], explanation=why["text"]).model_dump()}

    def risk(state):
        table = assess_all(bundle.panel, thresholds)
        me = table[table.station_id == state["station_id"]].iloc[0]
        peers = table[table.district == me.district]
        return {"risk": RiskOut(
            **{k: me[k] for k in ("risk", "reason", "slope_m_per_year", "latest_mbgl")},
            district_stations=len(peers),
            district_high=int(peers.risk.isin(["High", "Critical"]).sum())).model_dump()}

    def researcher(state):
        if index is None:
            return {"evidence": []}
        query = f"{state.get('request', '')} groundwater recharge conservation measures depletion causes"
        return {"evidence": index.search(query, k=4)}

    def recommender(state):
        level = state["risk"]["risk"]
        actions, source = PLAYBOOK[level], f"rule-based playbook for {level} risk"
        context = "\n".join(f"[{i}] {e['text']}" for i, e in enumerate(state["evidence"], 1))
        text = llm.generate(
            f"Request: {state.get('request')}\nRisk: {state['risk']}\n"
            f"Forecast: {state['prediction']['values']}\nPassages:\n{context or 'none'}\n"
            "Give 3-5 conservation actions, one per line, citing passages where they support one.")
        if text:
            actions = [l.strip("-*• ") for l in text.splitlines() if l.strip()]
            source = "AI-generated (Gemini)"
        note = ("Limitations: based on one station's trend; not a hydrogeological survey. "
                + ("" if state["evidence"] else "No supporting document evidence was found."))
        return {"recommendation": RecommendationOut(
            actions=actions, source=source, limitations=note).model_dump()}

    def reporter(state):
        return {"report_html": to_html(state)}

    def approval(state):
        decision = interrupt({"question": "Approve these recommendations?"})
        status = (f"APPROVED by {decision['reviewer']}" if decision["approved"]
                  else f"REJECTED by {decision['reviewer']}: recommendations not to be acted on")
        return {"approval": status, "report_html": to_html({**state, "approval": status}),
                "trace": [f"Human approval: {status}"]}

    g = StateGraph(AgentState)
    for key, label, fn in [("analyst", "Data Analyst Agent", analyst),
                           ("predictor", "Prediction Agent", predictor),
                           ("assessor", "Risk Assessment Agent", risk),
                           ("researcher", "Research Agent", researcher),
                           ("recommender", "Recommendation Agent", recommender),
                           ("reporter", "Report Generation Agent", reporter)]:
        g.add_node(key, node(label, fn))
    g.add_node("approval", approval)
    g.add_edge(START, "analyst")
    g.add_conditional_edges("analyst", lambda s: "reporter" if s.get("errors") else "predictor",
                            ["reporter", "predictor"])
    g.add_conditional_edges("predictor", lambda s: "assessor" if s.get("prediction") else "reporter",
                            ["assessor", "reporter"])
    g.add_edge("assessor", "researcher")
    g.add_edge("researcher", "recommender")
    g.add_edge("recommender", "reporter")
    g.add_conditional_edges("reporter", lambda s: "approval" if s.get("recommendation") else END,
                            ["approval", END])
    g.add_edge("approval", END)
    return g.compile(checkpointer=MemorySaver())


def approve(app, config: dict, approved: bool, reviewer: str) -> dict:
    return app.invoke(Command(resume={"approved": approved, "reviewer": reviewer}), config)
