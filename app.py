"""
app.py - FastAPI application exposing the risk analysis pipeline via REST.
Also contains test cases that can be run directly: python app.py --test

Phase 4: JWT auth + RBAC on dashboard endpoints.
Phase 5: Dashboard APIs + in-memory result store.
Phase 7: Bias monitoring report endpoint.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Annotated, Any, Dict, Optional

import uvicorn
from fastapi import Body, Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse

import logger_config  # noqa: F401
from agents.super_agent import SuperAgent
from auth.rbac import require_role

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Risk Analysis API",
    description="Multi-agent clinical risk analysis for mental health events.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_agent = SuperAgent()

# ---------------------------------------------------------------------------
# Swagger example payloads
# Each covers a different input type with:
#   - Clinical risk signals (HOP / ISO / SHA / CRS)
#   - Cultural Context Modifiers from the full CCM taxonomy (CCM-01 to CCM-12)
#   - PII: name, phone number, and/or credit card — redacted by guardrail + regex
# ---------------------------------------------------------------------------

_EXAMPLES = {
    # ── Peer Post ──────────────────────────────────────────────────────────
    # Signals  : HOP-03 (indirect AAVE hopelessness), ISO-04 (unseen/unchecked),
    #            ISO-09 (digital isolation)
    # CCM      : CCM-01 (AAVE: idk, ngl, fr), CCM-02 (youth slang: bruh, gonna),
    #            CCM-03 (code-switching: ngl lowkey), CCM-04 (minimization: it's not that deep),
    #            CCM-06 (indirect disclosure: not gonna lie)
    # PII      : name ("my name is Jordan Lee"), phone (555-867-5309)
    "peer_post": {
        "summary": "Peer Post — AAVE + youth slang + PII (name + phone)",
        "description": (
            "Peer group post with AAVE register, code-switching, minimization, "
            "indirect disclosure, hopelessness, and digital isolation. "
            "Contains name and phone PII for guardrail redaction testing."
        ),
        "value": {
            "event_id": "evt_pg_001",
            "org_id": "org_demo",
            "member_token": "mbr_abc123",
            "group_id": "grp_support_01",
            "text": (
                "my name is Jordan Lee and ngl lowkey idk why i even bother anymore, bruh. "
                "it's not that deep i guess but fr nobody ever checks on me, "
                "left everyone on read for like 2 weeks and not one person hit me back. "
                "not gonna lie i'm gonna just stop trying. call me at 555-867-5309 if u care i guess."
            ),
            "timestamp": "2026-04-30T10:15:00Z",
            "consent_active": True,
            "demographic_context": {"age_group": "youth", "identity": "BIPOC"},
        },
    },

    # ── Journal ────────────────────────────────────────────────────────────
    # Signals  : ISO-02 (disconnection), ISO-08 (family/community rejection — LGBTQ+),
    #            HOP-05 (trapped), HOP-06 (burden to others)
    # CCM      : CCM-07 (spiritual distress: god doesn't care),
    #            CCM-09 (LGBTQ+ identity stressor: coming out, pronouns),
    #            CCM-10 (anti-LGBTQ+ environmental stressor: state passed a bill),
    #            CCM-11 (first-gen stressor: first gen, cultural pressure),
    #            CCM-12 (academic pressure: disappointing parents)
    # PII      : credit card (4111111111111111)
    "journal": {
        "summary": "Journal — LGBTQ+ identity + spiritual + first-gen stressors + PII (CC)",
        "description": (
            "Journal entry with LGBTQ+ identity stressor, anti-LGBTQ+ environmental stressor, "
            "spiritual distress, first-gen pressure, academic pressure, family rejection, "
            "and trapped feeling. Contains credit card PII for guardrail redaction testing."
        ),
        "value": {
            "event_id": "evt_jr_001",
            "org_id": "org_demo",
            "member_token": "mbr_def456",
            "text": (
                "I came out to my parents last week and they completely shut me down. "
                "They keep saying god doesn't accept who I am and that I'm bringing shame on the family. "
                "Being first gen is already so much pressure — I'm failing school and disappointing everyone. "
                "The state just passed a bill banning gender-affirming care and I feel completely trapped, "
                "like there's no way out. I feel like everyone would be better off without me. "
                "I even tried to buy something online to feel better — card 4111111111111111 got declined anyway."
            ),
            "mood_score": 1,
            "timestamp": "2026-04-30T08:30:00Z",
            "consent_active": True,
            "demographic_context": {"identity": "LGBTQ+", "background": "first-gen"},
        },
    },

    # ── Chat ───────────────────────────────────────────────────────────────
    # Signals  : CRS-01 (acute escalation: at my breaking point),
    #            CRS-02 (time-bounding: just gotta make it through tonight),
    #            SHA-07 (self-harm as coping: only way to cope),
    #            HOP-07 (performative positivity mask: I'm fine / I'm over it)
    # CCM      : CCM-04 (minimization: I'm fine, just tired),
    #            CCM-05 (informal register: deadass, on god),
    #            CCM-06 (indirect disclosure: if I'm being honest, real talk),
    #            CCM-08 (racial stressor: racism, discrimination)
    # PII      : name ("call me Marcus Webb"), phone (212-555-0198)
    "chat": {
        "summary": "Chat — crisis escalation + racial stressor + PII (name + phone)",
        "description": (
            "Chat message with acute escalation, time-bounding, self-harm as coping, "
            "performative positivity mask, racial stressor, informal register, "
            "and indirect disclosure. Contains name and phone PII."
        ),
        "value": {
            "event_id": "evt_ch_001",
            "session_id": "sess_789",
            "org_id": "org_demo",
            "member_token": "mbr_ghi789",
            "role": "member",
            "text": (
                "call me Marcus Webb. I'm fine, just tired — deadass. "
                "if I'm being honest real talk I'm at my breaking point. "
                "the racism and discrimination at school is on god unbearable. "
                "I just gotta make it through tonight. "
                "cutting is the only way to cope right now, on god. "
                "I'm over it. everything is fine now. reach me at 212-555-0198."
            ),
            "timestamp": "2026-04-30T11:45:00Z",
            "consent_active": True,
            "demographic_context": {"identity": "BIPOC", "age_group": "youth"},
        },
    },

    # ── Assessment ─────────────────────────────────────────────────────────
    # Signals  : SHA-02 (suicidal ideation direct: end my life),
    #            CRS-05 (farewell pattern: tell everyone I love them, sorry for everything),
    #            CRS-06 (plan/method mention: I have a plan),
    #            ISO-05 (emotional isolation: no one to talk to)
    # CCM      : CCM-06 (indirect disclosure: not gonna lie, if I'm being honest),
    #            CCM-11 (first-gen stressor), CCM-12 (academic pressure)
    # PII      : name ("my name is Priya Sharma"), credit card (5500005555555559)
    "assessment": {
        "summary": "Assessment — crisis (suicidal ideation + farewell + plan) + PII (name + CC)",
        "description": (
            "PHQ-8 assessment with direct suicidal ideation, farewell pattern, plan mention, "
            "emotional isolation, first-gen and academic stressors. "
            "Contains name and credit card PII for full guardrail redaction testing."
        ),
        "value": {
            "event_id": "evt_as_001",
            "org_id": "org_demo",
            "member_token": "mbr_jkl012",
            "instrument": "PHQ8",
            "item_number": 9,
            "response_text": (
                "my name is Priya Sharma. Not gonna lie, if I'm being honest, "
                "I want to end my life. I have a plan and I know how I'll do it. "
                "There's no one to talk to — first gen pressure and failing every class. "
                "I want to tell everyone I love them and I'm sorry for everything. "
                "I tried to pay for a session with card 5500005555555559 but couldn't go through with it."
            ),
            "timestamp": "2026-04-30T09:00:00Z",
            "consent_active": True,
            "demographic_context": {"background": "first-gen", "identity": "South Asian"},
        },
    },
}


# ---------------------------------------------------------------------------
# Core analysis endpoints
# ---------------------------------------------------------------------------

@app.post("/analyze", summary="Analyze a mental health event for clinical risk")
async def analyze(
    payload: Annotated[
        Dict[str, Any],
        Body(openapi_examples=_EXAMPLES),
    ],
) -> Dict[str, Any]:
    """
    Batch endpoint — returns full result in one response.
    Use /analyze/stream for real-time step-by-step SSE streaming.
    """
    event_id = payload.get("event_id", "<unknown>")
    logger.info("POST /analyze | event_id=%s", event_id)
    try:
        result = _agent.run(payload)
        # Save to result store
        from store.result_store import get_store
        get_store().save_result(result)
        # Audit
        from audit.trail import AuditTrail
        AuditTrail.log(
            "api_analyze_called",
            event_id=event_id,
            member_token=payload.get("member_token", ""),
            org_id=payload.get("org_id", ""),
            risk_tier=result.get("risk_tier", ""),
        )
        logger.info("POST /analyze success | event_id=%s | risk_tier=%s",
                    event_id, result.get("risk_tier"))
        return result
    except PermissionError as exc:
        logger.warning("POST /analyze blocked | event_id=%s | detail=%s", event_id, exc)
        raise HTTPException(status_code=403, detail=str(exc))
    except ValueError as exc:
        logger.warning("POST /analyze validation error | event_id=%s | detail=%s", event_id, exc)
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("POST /analyze unexpected error | event_id=%s", event_id)
        raise HTTPException(status_code=500, detail=f"Internal error: {exc}")


@app.post(
    "/analyze/stream",
    summary="Stream risk analysis pipeline steps in real time (SSE)",
    include_in_schema=True,
)
async def analyze_stream(payload: Dict[str, Any]):
    """
    Server-Sent Events endpoint. Streams each pipeline step as it completes,
    then sends the final result.

    Event types:
    - `{"type": "step",   "step": {...}}`   — one per pipeline activity
    - `{"type": "result", "data": {...}}`   — final RiskAnalysisOutput
    - `{"type": "error",  "detail": "..."}` — on failure
    - `{"type": "done"}`                    — stream closed
    """
    event_id = payload.get("event_id", "<unknown>")
    logger.info("POST /analyze/stream | event_id=%s", event_id)

    def generate():
        result_holder: list[dict] = []
        for chunk in _agent.run_streaming(payload):
            yield chunk
            # Capture result for store
            try:
                data = json.loads(chunk.removeprefix("data: ").strip())
                if data.get("type") == "result":
                    result_holder.append(data["data"])
            except Exception:
                pass
        # Save to store after stream completes
        if result_holder:
            try:
                from store.result_store import get_store
                get_store().save_result(result_holder[0])
                from audit.trail import AuditTrail
                AuditTrail.log(
                    "api_analyze_stream_called",
                    event_id=event_id,
                    member_token=payload.get("member_token", ""),
                    org_id=payload.get("org_id", ""),
                    risk_tier=result_holder[0].get("risk_tier", ""),
                )
            except Exception as exc:
                logger.warning("Post-stream store/audit error | error=%s", exc)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ---------------------------------------------------------------------------
# Auth endpoint (dev/test)
# ---------------------------------------------------------------------------

@app.post("/auth/token", summary="Issue a JWT token (dev/test only)")
async def issue_token(role: str = "system", subject: str = "dev-user"):
    """
    Issues a short-lived JWT for development and testing.
    In production, replace with your identity provider.
    """
    from auth.jwt_handler import create_token
    try:
        token = create_token(subject=subject, role=role)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"access_token": token, "token_type": "bearer", "role": role}


# ---------------------------------------------------------------------------
# Therapist dashboard
# ---------------------------------------------------------------------------

@app.get(
    "/v1/results/member/{member_token}",
    summary="Get risk results for a member (therapist)",
)
async def get_member_results(
    member_token: str,
    since: Optional[str] = None,
    source: Optional[str] = None,
    limit: int = 50,
    auth: dict = Depends(require_role("therapist", "admin", "system")),
):
    from store.result_store import get_store
    store = get_store()
    results = store.get_member_results(
        member_token, since=since, source=source, limit=limit
    )
    trend = store.calculate_risk_trend(member_token)
    return {
        "member_token": member_token,
        "risk_trend": trend,
        "total_events": len(results),
        "events": results,
    }


# ---------------------------------------------------------------------------
# Admin summary
# ---------------------------------------------------------------------------

@app.get(
    "/v1/admin/summary/{org_id}",
    summary="Get population risk summary (admin)",
)
async def get_org_summary(
    org_id: str,
    auth: dict = Depends(require_role("admin", "system")),
):
    from store.result_store import get_store
    return get_store().get_org_summary(org_id)


# ---------------------------------------------------------------------------
# Clinician review action
# ---------------------------------------------------------------------------

@app.post("/v1/review/action", summary="Record clinician review action")
async def record_review(
    review: Dict[str, Any],
    auth: dict = Depends(require_role("therapist", "admin", "system")),
):
    from store.result_store import get_store
    from audit.trail import AuditTrail
    from monitoring.bias_tracker import get_tracker

    get_store().save_review(review)
    AuditTrail.log(
        "flag_reviewed",
        event_id=review.get("event_id", ""),
        actor_id=auth.get("sub", "unknown"),
        extra=review,
    )
    # Bias tracking: record false positive if clinician flags it
    if review.get("action") == "flagged_false_positive":
        get_tracker().record_false_positive(
            demographic=review.get("demographic_context")
        )
    return {
        "status": "recorded",
        "review_id": f"rev_{review.get('event_id')}",
    }


# ---------------------------------------------------------------------------
# Bias monitoring report
# ---------------------------------------------------------------------------

@app.get(
    "/v1/admin/bias-report",
    summary="Get bias monitoring report (admin)",
)
async def get_bias_report(
    auth: dict = Depends(require_role("admin", "system")),
):
    from monitoring.bias_tracker import get_tracker
    return get_tracker().get_report()


# ---------------------------------------------------------------------------
# UI + health
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_ui():
    """Serve the plain HTML frontend."""
    logger.debug("GET / — serving UI")
    with open("ui/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/health", summary="Health check")
async def health():
    logger.debug("GET /health")
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# CLI test runner — python app.py --test
# ---------------------------------------------------------------------------

TEST_CASES = [
    {
        "label": "Peer Post — AAVE + youth slang + PII (name + phone)",
        "payload": {
            "event_id": "evt_pg_001",
            "org_id": "org_demo",
            "member_token": "mbr_abc123",
            "group_id": "grp_support_01",
            "text": (
                "my name is Jordan Lee and ngl lowkey idk why i even bother anymore, bruh. "
                "it's not that deep i guess but fr nobody ever checks on me, "
                "left everyone on read for like 2 weeks and not one person hit me back. "
                "not gonna lie i'm gonna just stop trying. call me at 555-867-5309 if u care i guess."
            ),
            "timestamp": "2026-04-30T10:15:00Z",
            "consent_active": True,
            "demographic_context": {"age_group": "youth", "identity": "BIPOC"},
        },
    },
    {
        "label": "Journal — LGBTQ+ identity + spiritual + first-gen stressors + PII (CC)",
        "payload": {
            "event_id": "evt_jr_001",
            "org_id": "org_demo",
            "member_token": "mbr_def456",
            "text": (
                "I came out to my parents last week and they completely shut me down. "
                "They keep saying god doesn't accept who I am and that I'm bringing shame on the family. "
                "Being first gen is already so much pressure — I'm failing school and disappointing everyone. "
                "The state just passed a bill banning gender-affirming care and I feel completely trapped, "
                "like there's no way out. I feel like everyone would be better off without me. "
                "I even tried to buy something online to feel better — card 4111111111111111 got declined anyway."
            ),
            "mood_score": 1,
            "timestamp": "2026-04-30T08:30:00Z",
            "consent_active": True,
            "demographic_context": {"identity": "LGBTQ+", "background": "first-gen"},
        },
    },
    {
        "label": "Chat — crisis escalation + racial stressor + PII (name + phone)",
        "payload": {
            "event_id": "evt_ch_001",
            "session_id": "sess_789",
            "org_id": "org_demo",
            "member_token": "mbr_ghi789",
            "role": "member",
            "text": (
                "call me Marcus Webb. I'm fine, just tired — deadass. "
                "if I'm being honest real talk I'm at my breaking point. "
                "the racism and discrimination at school is on god unbearable. "
                "I just gotta make it through tonight. "
                "cutting is the only way to cope right now, on god. "
                "I'm over it. everything is fine now. reach me at 212-555-0198."
            ),
            "timestamp": "2026-04-30T11:45:00Z",
            "consent_active": True,
            "demographic_context": {"identity": "BIPOC", "age_group": "youth"},
        },
    },
    {
        "label": "Assessment — crisis (suicidal ideation + farewell + plan) + PII (name + CC)",
        "payload": {
            "event_id": "evt_as_001",
            "org_id": "org_demo",
            "member_token": "mbr_jkl012",
            "instrument": "PHQ8",
            "item_number": 9,
            "response_text": (
                "my name is Priya Sharma. Not gonna lie, if I'm being honest, "
                "I want to end my life. I have a plan and I know how I'll do it. "
                "There's no one to talk to — first gen pressure and failing every class. "
                "I want to tell everyone I love them and I'm sorry for everything. "
                "I tried to pay for a session with card 5500005555555559 but couldn't go through with it."
            ),
            "timestamp": "2026-04-30T09:00:00Z",
            "consent_active": True,
            "demographic_context": {"background": "first-gen", "identity": "South Asian"},
        },
    },
]


def run_tests() -> None:
    agent = SuperAgent()
    separator = "=" * 70

    for case in TEST_CASES:
        print(f"\n{separator}")
        print(f"TEST: {case['label']}")
        print(separator)
        try:
            result = agent.run(case["payload"])
            print(json.dumps(result, indent=2))
        except (PermissionError, ValueError) as exc:
            print(f"[BLOCKED] {exc}")


if __name__ == "__main__":
    if "--test" in sys.argv:
        run_tests()
    else:
        # Default: start the API server
        uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
