"""
app.py - FastAPI application exposing the risk analysis pipeline via REST.
Also contains test cases that can be run directly: python app.py
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from agents.super_agent import SuperAgent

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


@app.post("/analyze", summary="Analyze a mental health event for clinical risk")
async def analyze(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Accepts any of the 4 supported event types:
    - peer-post
    - journal
    - chat
    - assessment

    Returns a structured RiskAnalysisOutput JSON.
    """
    try:
        result = _agent.run(payload)
        return result
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Internal error: {exc}")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_ui():
    """Serve the plain HTML frontend."""
    with open("ui/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/health", summary="Health check")
async def health():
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
