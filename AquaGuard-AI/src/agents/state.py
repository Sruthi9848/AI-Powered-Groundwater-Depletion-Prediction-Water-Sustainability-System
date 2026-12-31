"""Shared graph state and the structured output of each agent."""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from pydantic import BaseModel


class PredictionOut(BaseModel):
    station_id: str
    model: str
    values: list[dict]
    explained_by: str
    explanation: str


class RiskOut(BaseModel):
    risk: str
    reason: str
    slope_m_per_year: float
    latest_mbgl: float
    district_stations: int
    district_high: int


class RecommendationOut(BaseModel):
    actions: list[str]
    source: str
    limitations: str


class AgentState(TypedDict, total=False):
    station_id: str
    request: str
    horizon: int
    quality: dict
    prediction: dict
    risk: dict
    evidence: list[dict]
    recommendation: dict
    approval: str
    report_html: str
    errors: Annotated[list[str], operator.add]
    trace: Annotated[list[str], operator.add]
