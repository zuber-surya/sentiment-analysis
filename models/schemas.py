"""
schemas.py - Pydantic models for input validation and output structure.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Input schemas
# ---------------------------------------------------------------------------

class PeerPostEvent(BaseModel):
    event_id: str
    org_id: str
    member_token: str
    group_id: Optional[str] = None
    text: str
    timestamp: str
    consent_active: bool


class JournalEvent(BaseModel):
    event_id: str
    org_id: str
    member_token: str
    text: str
    mood_score: Optional[int] = None
    timestamp: str
    consent_active: bool


class ChatEvent(BaseModel):
    event_id: str
    session_id: Optional[str] = None
    org_id: str
    member_token: str
    role: Optional[str] = None
    text: str
    timestamp: str
    consent_active: bool


class AssessmentEvent(BaseModel):
    event_id: str
    org_id: str
    member_token: str
    instrument: Optional[str] = None
    item_number: Optional[int] = None
    response_text: str
    timestamp: str
    consent_active: bool


# ---------------------------------------------------------------------------
# Internal pipeline models
# ---------------------------------------------------------------------------

class NormalizedEvent(BaseModel):
    event_id: str
    member_token: str
    source_type: Literal["peer-post", "journal", "chat", "assessment"]
    text: str
    timestamp: str


class ActiveSignal(BaseModel):
    code: str
    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class NLPResult(BaseModel):
    risk_tier: Literal["low", "moderate", "high", "crisis"]
    risk_score: float = Field(..., ge=0.0, le=1.0)
    signals: List[ActiveSignal]
    cultural_context: List[str]


# ---------------------------------------------------------------------------
# Pipeline log models
# ---------------------------------------------------------------------------

class PipelineStep(BaseModel):
    step: str
    status: Literal["completed", "warning", "error", "skipped"]
    detail: str
    timestamp: str


class PipelineLog(BaseModel):
    steps: List[PipelineStep]
    metadata: Dict[str, Any]


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

class RiskAnalysisOutput(BaseModel):
    event_id: str
    member_token: str
    risk_tier: Literal["low", "moderate", "high", "crisis"]
    risk_score: float = Field(..., ge=0.0, le=1.0)
    active_signals: List[ActiveSignal]
    cultural_context: List[str]
    explanation: List[str]
    recommended_action: str
    metadata: dict
    pipeline_log: PipelineLog
