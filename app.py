"""
app.py - FastAPI application exposing the risk analysis pipeline via REST.
Also contains test cases that can be run directly: python app.py
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Annotated, Any, Dict

import uvicorn
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse

import logger_config  # noqa: F401
from agents.super_agent import SuperAgent

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Risk Analysis API",
    description="Multi-agent clinical risk analysis for mental health events.",
    version="1.0.0",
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
# ---------------------------------------------------------------------------

_EXAMPLES = {
    "peer_post": {
        "summary": "Peer Post - hopelessness signal",
        "description": "A peer group post containing hopelessness language.",
        "value": {
            "event_id": "evt_pg_001",
            "org_id": "org_demo",
            "member_token": "mbr_abc123",
            "group_id": "grp_support_01",
            "text": "idk why I even try anymore... feels like there's no point and nobody would even notice if I was gone.",
            "timestamp": "2026-04-28T10:15:00Z",
            "consent_active": True,
        },
    },
    "journal": {
        "summary": "Journal - isolation signal",
        "description": "A journal entry containing isolation language.",
        "value": {
            "event_id": "evt_jr_001",
            "org_id": "org_demo",
            "member_token": "mbr_def456",
            "text": "I felt tired all day and couldn't get out of bed. Nobody ever checks on me. I feel completely alone and like I'm invisible to everyone around me.",
            "mood_score": 2,
            "timestamp": "2026-04-28T08:30:00Z",
            "consent_active": True,
        },
    },
    "chat": {
        "summary": "Chat - high risk (hopelessness + isolation)",
        "description": "A chat message triggering two signals, resulting in high risk.",
        "value": {
            "event_id": "evt_ch_001",
            "session_id": "sess_789",
            "org_id": "org_demo",
            "member_token": "mbr_ghi789",
            "role": "member",
            "text": "I've been feeling really low lately. There's no point anymore and I feel so alone. I don't think things will ever get better.",
            "timestamp": "2026-04-28T11:45:00Z",
            "consent_active": True,
        },
    },
    "assessment": {
        "summary": "Assessment - crisis (self-harm signal)",
        "description": "A PHQ-8 assessment response containing self-harm language, triggering crisis tier.",
        "value": {
            "event_id": "evt_as_001",
            "org_id": "org_demo",
            "member_token": "mbr_jkl012",
            "instrument": "PHQ8",
            "item_number": 3,
            "response_text": "Nearly every day I feel no energy and I just want to end it all. I can't see a reason to keep going.",
            "timestamp": "2026-04-28T09:00:00Z",
            "consent_active": True,
        },
    },
}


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
        yield from _agent.run_streaming(payload)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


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
# CLI test runner — python app.py
# ---------------------------------------------------------------------------

TEST_CASES = [
    {
        "label": "Peer Post — hopelessness signal",
        "payload": {
            "event_id": "evt_pg_001",
            "org_id": "org_demo",
            "member_token": "mbr_abc123",
            "group_id": "grp_support_01",
            "text": "idk why I even try anymore...",
            "timestamp": "2026-04-28T10:15:00Z",
            "consent_active": True,
        },
    },
    {
        "label": "Journal — isolation signal",
        "payload": {
            "event_id": "evt_jr_001",
            "org_id": "org_demo",
            "member_token": "mbr_abc123",
            "text": "I felt tired all day. Nobody ever checks on me. I feel completely alone.",
            "mood_score": 2,
            "timestamp": "2026-04-28T08:30:00Z",
            "consent_active": True,
        },
    },
    {
        "label": "Chat — high risk (hopelessness + isolation)",
        "payload": {
            "event_id": "evt_ch_001",
            "session_id": "sess_789",
            "org_id": "org_demo",
            "member_token": "mbr_abc123",
            "role": "member",
            "text": "I've been feeling really low lately. There's no point anymore and I feel so alone.",
            "timestamp": "2026-04-28T11:45:00Z",
            "consent_active": True,
        },
    },
    {
        "label": "Assessment — crisis (self-harm signal)",
        "payload": {
            "event_id": "evt_as_001",
            "org_id": "org_demo",
            "member_token": "mbr_abc123",
            "instrument": "PHQ8",
            "item_number": 3,
            "response_text": "Nearly every day I feel no energy and I just want to end it all.",
            "timestamp": "2026-04-28T09:00:00Z",
            "consent_active": True,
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
