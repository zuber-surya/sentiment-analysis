"""
super_agent.py - Orchestrates the full multi-agent risk analysis pipeline.
Supports both batch (run) and streaming (run_streaming) modes.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Generator

from agents.action_agent import ActionAgent
from agents.explainability_agent import ExplainabilityAgent
from agents.nlp_agent import NLPAgent
from agents.preprocessing_agent import PreprocessingAgent
from models.schemas import PipelineLog, PipelineStep, RiskAnalysisOutput

logger = logging.getLogger(__name__)

# Callback type: receives a PipelineStep as soon as it is emitted
StepCallback = Callable[[PipelineStep], None]


class SuperAgent:
    """
    Entry point for the risk analysis pipeline.

    Two execution modes:
      run()            — batch, returns full result dict
      run_streaming()  — generator, yields SSE-formatted strings in real time
    """

    def __init__(self) -> None:
        logger.debug("Initialising SuperAgent and sub-agents.")
        self._preprocessing = PreprocessingAgent()
        self._nlp = NLPAgent()
        self._explainability = ExplainabilityAgent()
        self._action = ActionAgent()
        logger.info("SuperAgent ready.")

    # ------------------------------------------------------------------
    # Batch mode (used by POST /analyze and CLI tests)
    # ------------------------------------------------------------------

    def run(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        all_steps: list[PipelineStep] = []
        result = None

        for event in self._execute(raw, on_step=all_steps.append):
            if event["type"] == "result":
                result = event["data"]

        return result

    # ------------------------------------------------------------------
    # Streaming mode (used by GET /analyze/stream)
    # ------------------------------------------------------------------

    def run_streaming(self, raw: Dict[str, Any]) -> Generator[str, None, None]:
        """
        Yields SSE-formatted strings:
          data: {"type": "step",   "step": {...}}
          data: {"type": "result", "data": {...}}
          data: {"type": "error",  "detail": "..."}
          data: {"type": "done"}
        """
        try:
            for event in self._execute(raw, on_step=None, streaming=True):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            logger.exception("Streaming pipeline error")
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"
        finally:
            yield "data: {\"type\": \"done\"}\n\n"

    # ------------------------------------------------------------------
    # Core execution (shared by both modes)
    # ------------------------------------------------------------------

    def _execute(
        self,
        raw: Dict[str, Any],
        on_step: StepCallback | None,
        streaming: bool = False,
    ):
        """
        Generator that yields event dicts.
        If on_step is provided, also calls it for each step (batch mode).
        """
        event_id = raw.get("event_id", "<unknown>")
        org_id   = raw.get("org_id", "unknown")
        all_steps: list[PipelineStep] = []
        logger.info("Pipeline started | event_id=%s | streaming=%s", event_id, streaming)

        def emit_step(step: PipelineStep):
            all_steps.append(step)
            if on_step:
                on_step(step)
            return {"type": "step", "step": step.model_dump()}

        # ── Step 1: Preprocessing ──────────────────────────────────────
        yield emit_step(PipelineStep(
            step="Pipeline Started",
            status="completed",
            detail=f"Received event_id={event_id} - org_id={org_id}",
            timestamp=_now(),
        ))

        normalized, pre_steps = self._preprocessing.run(raw, on_step=lambda s: None)
        for s in pre_steps:
            yield emit_step(s)

        logger.info("[Step 1] Preprocessing complete | event_id=%s", normalized.event_id)

        # ── Step 2: NLP ────────────────────────────────────────────────
        nlp_result, nlp_steps = self._nlp.run(normalized, on_step=lambda s: None)
        for s in nlp_steps:
            yield emit_step(s)

        logger.info("[Step 2] NLP complete | event_id=%s | risk_tier=%s",
                    normalized.event_id, nlp_result.risk_tier)

        # ── Step 3: Explainability ─────────────────────────────────────
        llm_phrases = getattr(nlp_result, "_llm_phrases", None)
        explanation = self._explainability.run(normalized, nlp_result.signals, llm_phrases=llm_phrases)
        yield emit_step(PipelineStep(
            step="Explainability",
            status="completed",
            detail=f"Extracted {len(explanation)} key phrase(s): {explanation}",
            timestamp=_now(),
        ))

        # ── Step 4: Action mapping ─────────────────────────────────────
        recommended_action = self._action.run(nlp_result.risk_tier)
        yield emit_step(PipelineStep(
            step="Action Mapping",
            status="completed",
            detail=f"risk_tier '{nlp_result.risk_tier}' mapped to action '{recommended_action}'",
            timestamp=_now(),
        ))

        # ── Step 5: Assemble & yield result ───────────────────────────
        pipeline_log = PipelineLog(
            steps=all_steps,
            metadata={
                "source_type":  normalized.source_type,
                "org_id":       org_id,
                "event_id":     normalized.event_id,
                "member_token": normalized.member_token,
                "timestamp":    normalized.timestamp,
                "total_steps":  len(all_steps),
                "text_length":  len(normalized.text),
                "word_count":   len(normalized.text.split()),
            },
        )

        output = RiskAnalysisOutput(
            event_id=normalized.event_id,
            member_token=normalized.member_token,
            risk_tier=nlp_result.risk_tier,
            risk_score=nlp_result.risk_score,
            active_signals=nlp_result.signals,
            cultural_context=nlp_result.cultural_context,
            explanation=explanation,
            recommended_action=recommended_action,
            metadata={
                "source_type": normalized.source_type,
                "timestamp":   normalized.timestamp,
            },
            pipeline_log=pipeline_log,
        )

        result = json.loads(output.model_dump_json())
        logger.info("Pipeline complete | event_id=%s | risk_tier=%s | steps=%d",
                    normalized.event_id, result["risk_tier"], len(all_steps))

        yield {"type": "result", "data": result}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3] + "Z"
