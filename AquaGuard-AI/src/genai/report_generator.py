"""HTML and PDF assessment report with provenance labels."""
from __future__ import annotations

import io
from html import escape

from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def sections(state: dict) -> list[tuple[str, list[str]]]:
    out = [("Status", [state.get("approval", "DRAFT: awaiting human approval")])]
    q = state.get("quality") or {}
    out.append(("Data quality (measured)", [
        f"{q.get('rows', 0)} rows, {q.get('stations', 0)} stations, "
        f"{q.get('date_min')} to {q.get('date_max')}.", *q.get("warnings", [])]))
    if q.get("contains_synthetic"):
        out.insert(1, ("WARNING", ["SYNTHETIC demonstration data. Not real measurements."]))
    if state.get("errors"):
        out.append(("Errors", state["errors"]))
    if p := state.get("prediction"):
        out.append((f"Forecast for {p['station_id']} (model prediction: {p['model']})", [
            f"{r['label']}: {r['forecast_mbgl']:.2f} m bgl (range {r['lower']:.2f} to {r['upper']:.2f})"
            for r in p["values"]] + [f"Main drivers ({p['explained_by']}): {p['explanation']}"]))
    if r := state.get("risk"):
        out.append(("Risk (analytical rule)", [
            f"{r['risk']}. {r['reason']}",
            f"District: {r['district_high']} of {r['district_stations']} stations High or Critical."]))
    if "evidence" in state:
        ev = state["evidence"]
        out.append(("Evidence (retrieved from documents)",
                    [f"[{i}] {e['document']}, p.{e['page']}: {e['text'][:350]}"
                     for i, e in enumerate(ev, 1)] or ["No sufficient evidence found."]))
    if rec := state.get("recommendation"):
        out.append((f"Recommendations ({rec['source']})", rec["actions"] + [rec["limitations"]]))
    return out


def to_html(state: dict) -> str:
    body = "".join(f"<h2>{escape(t)}</h2>" + "".join(f"<p>{escape(str(x))}</p>" for x in items)
                   for t, items in sections(state))
    return ("<!DOCTYPE html><meta charset='utf-8'><title>AquaGuard report</title>"
            "<body style='font-family:sans-serif;max-width:760px;margin:auto'>"
            f"<h1>AquaGuard AI: Groundwater Assessment</h1>{body}</body>")


def to_pdf(state: dict) -> bytes:
    styles = getSampleStyleSheet()
    story = [Paragraph("AquaGuard AI: Groundwater Assessment", styles["Title"])]
    for title, items in sections(state):
        story.append(Paragraph(escape(title), styles["Heading2"]))
        story += [Paragraph(escape(str(x)), styles["BodyText"]) for x in items]
        story.append(Spacer(1, 6))
    buffer = io.BytesIO()
    SimpleDocTemplate(buffer).build(story)
    return buffer.getvalue()
