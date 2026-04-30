"""
schemas.py - Pydantic models for input validation and output structure.
Full VASL ALAP V1 schema including SHAP attribution, language detection,
demographic context, and pipeline log.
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
    # Optional demographic context for bias monitoring (never required)
    demographic_context: Optional[Dict[str, str]] = None


class JournalEvent(BaseModel):
    event_id: str
    org_id: str
    member_token: str
    text: str
    mood_score: Optional[int] = None
    timestamp: str
    consent_active: bool
    demographic_context: Optional[Dict[str, str]] = None


class ChatEvent(BaseModel):
    event_id: str
    session_id: Optional[str] = None
    org_id: str
    member_token: str
    role: Optional[str] = None
    text: str
    timestamp: str
    consent_active: bool
    demographic_context: Optional[Dict[str, str]] = None


class AssessmentEvent(BaseModel):
    event_id: str
    org_id: str
    member_token: str
    instrument: Optional[str] = None
    item_number: Optional[int] = None
    response_text: str
    timestamp: str
    consent_active: bool
    demographic_context: Optional[Dict[str, str]] = None


# ---------------------------------------------------------------------------
# Internal pipeline models
# ---------------------------------------------------------------------------

class NormalizedEvent(BaseModel):
    event_id: str
    member_token: str
    source_type: Literal["peer-post", "journal", "chat", "assessment"]
    text: str
    timestamp: str
    org_id: str = "unknown"
    lang_code: str = "en"
    lang_confidence: float = 1.0
    lang_uncertain: bool = False
    demographic_context: Optional[Dict[str, str]] = None


class ActiveSignal(BaseModel):
    code: str
    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    dimension: Optional[str] = None


class ShapAttribution(BaseModel):
    """SHAP-style token attribution — which span triggered which signal."""
    span: str
    weight: float = Field(..., ge=0.0, le=1.0)
    signal: str
    label: str


class NLPResult(BaseModel):
    risk_tier: Literal["low", "moderate", "high", "crisis"]
    risk_score: float = Field(..., ge=0.0, le=1.0)
    signals: List[ActiveSignal]
    cultural_context: List[str]
    shap_attributions: List[ShapAttribution] = Field(default_factory=list)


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
    shap_attributions: List[ShapAttribution] = Field(default_factory=list)
    explanation: List[str]
    recommended_action: str
    metadata: dict
    pipeline_log: PipelineLog
    lang_uncertain: bool = False


# ---------------------------------------------------------------------------
# Dashboard / review schemas
# ---------------------------------------------------------------------------

class ReviewAction(BaseModel):
    event_id: str
    member_token: str
    action: Literal[
        "contacted_member",
        "scheduled_session",
        "escalated_to_crisis",
        "no_action_required",
        "flagged_false_positive",
    ]
    clinician_notes: Optional[str] = None
    reviewed_at: str
    reviewer_id: Optional[str] = None
    demographic_subgroup: Optional[str] = None  # for bias tracking
