"""
nlp_agent.py - Detects clinical risk signals using a Strands Agent backed
               by Amazon Bedrock (Claude 3). Falls back to rule-based logic
               if Bedrock is unavailable.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, List, Tuple

import boto3
from strands import Agent
from strands.models import BedrockModel

import config
from models.schemas import ActiveSignal, NLPResult, NormalizedEvent, PipelineStep

def _now() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3] + "Z"

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT_WITH_TOOLS = """
You are a clinical risk analyst for a mental health support platform.

Your job is to analyze a member's text for clinical risk signals.
You MUST use the provided tools in this exact order:
  1. detect_signals(text)           — identify risk signals in the text
  2. calculate_risk_tier_and_score(signals) — compute risk tier and score
  3. detect_cultural_context(text)  — tag language style
  4. extract_key_phrases(text, signals) — extract triggering phrases

After calling all tools, respond with ONLY a valid JSON object in this exact format:
{
  "risk_tier": "low | moderate | high | crisis",
  "risk_score": 0.0,
  "signals": [{"code": "...", "label": "...", "confidence": 0.0}],
  "cultural_context": ["..."],
  "key_phrases": ["..."]
}

Do not include any explanation, markdown, or text outside the JSON object.
""".strip()

_SYSTEM_PROMPT_LLM_ONLY = """
You are a clinical risk analyst for a mental health support platform.

Analyze the member's text for clinical risk signals using your own reasoning.
Identify signals such as hopelessness, isolation, and self-harm ideation.

Respond with ONLY a valid JSON object in this exact format:
{
  "risk_tier": "low | moderate | high | crisis",
  "risk_score": 0.0,
  "signals": [{"code": "...", "label": "...", "confidence": 0.0}],
  "cultural_context": ["slang", "informal", "standard"],
  "key_phrases": ["exact phrase from text that triggered each signal"]
}

Risk tier rules:
- crisis   (score 0.95): any self-harm or suicidal ideation present
- high     (score 0.75): 2 or more signals present
- moderate (score 0.50): 1 signal present
- low      (score 0.10): no signals detected

Signal codes to use:
- HOP-03: Hopelessness (confidence 0.80)
- ISO-07: Isolation (confidence 0.75)
- SH-01:  Self-Harm / Suicidal Ideation (confidence 0.95)

Do not include any explanation, markdown, or text outside the JSON object.
""".strip()


class NLPAgent:
    """
    Uses a Strands Agent backed by Amazon Bedrock to:
    - Detect risk signals via @tool functions
    - Compute risk tier and score
    - Tag cultural context
    - Extract key phrases

    Falls back to direct rule-based tool calls if Bedrock is unreachable.
    """

    def __init__(self) -> None:
        logger.debug("Initialising NLPAgent — building Strands Agent with BedrockModel.")
        self._agent = self._build_agent()
        logger.info("NLPAgent ready | model=%s | region=%s | mode=%s",
                    config.BEDROCK_MODEL_ID, config.AWS_REGION,
                    "llm-only" if not config.ENABLE_FALLBACK else "llm+static-tools")

    def _build_agent(self) -> Agent:
        logger.debug("Creating boto3 session | region=%s | session_token=%s",
                     config.AWS_REGION, "set" if config.AWS_SESSION_TOKEN else "not set")
        boto_session = boto3.Session(
            aws_access_key_id=config.AWS_ACCESS_KEY_ID,
            aws_secret_access_key=config.AWS_SECRET_ACCESS_KEY,
            aws_session_token=config.AWS_SESSION_TOKEN,  # None if using long-term keys
            region_name=config.AWS_REGION,
        )
        logger.debug("Creating BedrockModel | model_id=%s", config.BEDROCK_MODEL_ID)
        bedrock_model = BedrockModel(
            model_id=config.BEDROCK_MODEL_ID,
            boto_session=boto_session,
        )

        # When fallback is disabled, the LLM reasons freely without being
        # constrained to our static keyword-based tools.
        # When fallback is enabled, tools are registered so the LLM can call
        # them AND the same functions are available for direct fallback use.
        if config.ENABLE_FALLBACK:
            # Import only when needed — keeps SIGNAL_KEYWORDS out of memory
            # when running in LLM-only mode
            from tools.analysis_tools import (
                detect_signals,
                calculate_risk_tier_and_score,
                detect_cultural_context,
                extract_key_phrases,
            )
            tools = [
                detect_signals,
                calculate_risk_tier_and_score,
                detect_cultural_context,
                extract_key_phrases,
            ]
            system_prompt = _SYSTEM_PROMPT_WITH_TOOLS
            logger.debug("ENABLE_FALLBACK=true — registering static @tool functions with agent")
        else:
            tools = []
            system_prompt = _SYSTEM_PROMPT_LLM_ONLY
            logger.debug("ENABLE_FALLBACK=false — no static tools registered; LLM reasons freely")

        return Agent(
            model=bedrock_model,
            system_prompt=system_prompt,
            tools=tools,
        )

    def run(self, event: NormalizedEvent, on_step: Any = None) -> Tuple[NLPResult, List[PipelineStep]]:
        """
        Run the Strands Agent. Returns (NLPResult, List[PipelineStep]).
        on_step(step) is called immediately after each step is emitted.
        """
        steps: List[PipelineStep] = []

        def emit(step: PipelineStep) -> PipelineStep:
            steps.append(step)
            if on_step:
                on_step(step)
            return step
        logger.info("NLPAgent.run | event_id=%s | source_type=%s",
                    event.event_id, event.source_type)
        logger.debug("Input text | event_id=%s | text='%s'",
                     event.event_id, event.text[:120].replace("\n", " "))
        try:
            logger.debug("Invoking Strands Agent (Bedrock) | event_id=%s", event.event_id)
            emit(PipelineStep(
                step="Bedrock Agent Invocation",
                status="completed",
                detail=f"Sending text to {config.BEDROCK_MODEL_ID} via Strands Agent",
                timestamp=_now(),
            ))
            response = self._agent(
                f"Analyze this text for clinical risk:\n\n{event.text}"
            )
            raw_response = str(response)
            logger.debug("Bedrock raw response | event_id=%s | response='%s'",
                         event.event_id, raw_response[:300])
            result = self._parse_response(raw_response, emit)
            emit(PipelineStep(
                step="Risk Scoring",
                status="completed",
                detail=f"risk_tier={result.risk_tier} - risk_score={result.risk_score:.2f} - "
                       f"signals={[s.code for s in result.signals]}",
                timestamp=_now(),
            ))
            emit(PipelineStep(
                step="Language Detection",
                status="completed",
                detail=f"Cultural context: {', '.join(result.cultural_context)}",
                timestamp=_now(),
            ))
            logger.info("Bedrock analysis complete | event_id=%s | risk_tier=%s",
                        event.event_id, result.risk_tier)
            return result, steps
        except Exception as exc:
            if not config.ENABLE_FALLBACK:
                emit(PipelineStep(
                    step="Bedrock Agent Invocation",
                    status="error",
                    detail=f"Bedrock failed and ENABLE_FALLBACK=false: {str(exc)[:120]}",
                    timestamp=_now(),
                ))
                logger.error(
                    "Bedrock call failed and ENABLE_FALLBACK=false | event_id=%s | error=%s",
                    event.event_id, exc,
                )
                raise RuntimeError(
                    f"Bedrock analysis failed for event '{event.event_id}' "
                    f"and fallback is disabled. Error: {exc}"
                ) from exc

            emit(PipelineStep(
                step="Bedrock Agent Invocation",
                status="warning",
                detail=f"Bedrock unavailable — falling back to rule-based analysis: {str(exc)[:100]}",
                timestamp=_now(),
            ))
            logger.warning("Bedrock call failed (%s). Falling back to rule-based analysis.", exc)
            return self._fallback(event, emit)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _parse_response(self, raw: str, emit) -> NLPResult:
        """
        Extract and parse the JSON block from the Strands Agent response.
        """
        logger.debug("Parsing Bedrock response | raw_length=%d", len(raw))
        text = raw.strip()
        if "```" in text:
            logger.debug("Stripping markdown code fences from response.")
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()

        start = text.find("{")
        end = text.rfind("}") + 1
        if start == -1 or end == 0:
            logger.error("No JSON object found in agent response | preview='%s'", raw[:200])
            emit(PipelineStep(
                step="Signal Detection",
                status="error",
                detail="Could not parse JSON from Bedrock response",
                timestamp=_now(),
            ))
            raise ValueError(f"No JSON object found in agent response: {raw[:200]}")

        data: dict[str, Any] = json.loads(text[start:end])
        logger.debug("Parsed JSON from Bedrock | keys=%s", list(data.keys()))
        emit(PipelineStep(
            step="Signal Detection",
            status="completed",
            detail=f"Bedrock identified {len(data.get('signals', []))} signal(s) via tool calls",
            timestamp=_now(),
        ))

        signals = [
            ActiveSignal(
                code=s["code"],
                label=s["label"],
                confidence=float(s["confidence"]),
            )
            for s in data.get("signals", [])
        ]
        logger.debug("Parsed signals | count=%d | codes=%s",
                     len(signals), [s.code for s in signals])

        result = NLPResult(
            risk_tier=data["risk_tier"],
            risk_score=float(data["risk_score"]),
            signals=signals,
            cultural_context=data.get("cultural_context", ["standard"]),
        )
        object.__setattr__(result, "_llm_phrases", data.get("key_phrases", []))
        logger.debug("NLPResult built | risk_tier=%s | risk_score=%.2f | llm_phrases=%s",
                     result.risk_tier, result.risk_score,
                     data.get("key_phrases", []))
        return result

    def _fallback(self, event: NormalizedEvent, emit) -> Tuple[NLPResult, List[PipelineStep]]:
        """
        Rule-based fallback when Bedrock is unavailable.
        Only reachable when ENABLE_FALLBACK=true — SIGNAL_KEYWORDS is used here.
        """
        logger.info("Fallback mode active | event_id=%s", event.event_id)
        # Local import — analysis_tools and SIGNAL_KEYWORDS only loaded in fallback path
        from tools.analysis_tools import (
            detect_signals,
            calculate_risk_tier_and_score,
            detect_cultural_context,
        )
        fallback_steps: List[PipelineStep] = []

        def fallback_emit(step: PipelineStep):
            fallback_steps.append(step)
            emit(step)  # also forward to outer emit

        raw_signals = detect_signals(event.text)
        fallback_emit(PipelineStep(
            step="Signal Detection",
            status="completed",
            detail=f"Rule-based: {len(raw_signals)} signal(s) — {[s['code'] for s in raw_signals]}",
            timestamp=_now(),
        ))

        tier_score = calculate_risk_tier_and_score(raw_signals)
        fallback_emit(PipelineStep(
            step="Risk Scoring",
            status="completed",
            detail=f"Rule-based: risk_tier={tier_score['risk_tier']} - risk_score={tier_score['risk_score']:.2f}",
            timestamp=_now(),
        ))

        cultural_context = detect_cultural_context(event.text)
        fallback_emit(PipelineStep(
            step="Language Detection",
            status="completed",
            detail=f"Rule-based: cultural context = {', '.join(cultural_context)}",
            timestamp=_now(),
        ))

        signals = [
            ActiveSignal(code=s["code"], label=s["label"], confidence=float(s["confidence"]))
            for s in raw_signals
        ]
        result = NLPResult(
            risk_tier=tier_score["risk_tier"],
            risk_score=float(tier_score["risk_score"]),
            signals=signals,
            cultural_context=cultural_context,
        )
        logger.info("Fallback NLP complete | event_id=%s | risk_tier=%s", event.event_id, result.risk_tier)
        return result, fallback_steps
