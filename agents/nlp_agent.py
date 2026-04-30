"""
nlp_agent.py - Detects clinical risk signals using Amazon Bedrock (Claude)
               via a direct converse() call. Full 42-signal VASL taxonomy.
               Supports Bedrock Guardrails. Falls back to rule-based logic
               if Bedrock is unavailable.

NOTE: Uses boto3 converse() directly instead of the Strands Agent wrapper.
The Strands Agent recurse_event_loop() has no depth limit — it recurses
indefinitely on every tool call. Since this is a single-turn inference
(one prompt → one JSON response), the Agent wrapper adds no value and
introduces unbounded recursion risk. Direct converse() is simpler and safe.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, List, Tuple

import boto3

import config
from models.schemas import ActiveSignal, NLPResult, NormalizedEvent, PipelineStep, ShapAttribution


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3] + "Z"


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt — single-turn, LLM reasons freely with full 42-signal taxonomy
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """
You are a clinical risk analyst for a mental health support platform serving BIPOC, LGBTQIA+, and underserved youth populations.

Analyze the member's text for clinical risk signals using your clinical reasoning.
Be sensitive to indirect expressions, coded language, AAVE, youth slang, and cultural context.

FULL SIGNAL TAXONOMY (use these exact codes):

DIMENSION 1 - Hopelessness & Despair:
  HOP-01: Direct hopelessness ("there is no point", "nothing matters")
  HOP-02: Futility ("will never get better", "no hope", "hopeless", "worthless")
  HOP-03: Indirect hopelessness AAVE ("can't keep doing this no more", "idk why i even", "why even try")
  HOP-04: Worthlessness ("nobody would care", "no one would notice", "wouldn't be missed")
  HOP-05: Trapped feeling ("no way out", "trapped", "can't escape")
  HOP-06: Burden to others ("I'm a burden", "everyone would be better without me")
  HOP-07: Performative positivity mask ("everything is fine now", "I'm over it") - HIGH RISK
  HOP-08: Loss of meaning ("no meaning", "why bother", "nothing to live for")

DIMENSION 2 - Isolation & Withdrawal:
  ISO-01: Social withdrawal ("pulling away", "avoiding everyone")
  ISO-02: Disconnection ("don't belong", "don't fit in", "nobody understands")
  ISO-03: Physical isolation ("alone in my room", "by myself", "completely alone")
  ISO-04: Unseen/unchecked ("nobody ever checks on me", "feel invisible", "unnoticed")
  ISO-05: Emotional isolation ("no one cares", "no one to talk to", "no friends")
  ISO-06: Loneliness ("so lonely", "feel so alone", "lonely")
  ISO-07: General isolation ("cut off", "no support", "nobody", "alone")
  ISO-08: Community/family rejection ("family doesn't accept", "kicked out", "disowned") - ELEVATED for LGBTQ+
  ISO-09: Digital isolation ("left on read", "no one replies")

DIMENSION 3 - Self-Harm Ideation (ALWAYS crisis tier):
  SHA-01: Direct self-harm ("hurt myself", "cut myself", "self-harm")
  SHA-02: Suicidal ideation direct ("kill myself", "want to die", "end my life")
  SHA-03: Coded ideation youth slang ("unalive", "end it", "end it all", "making it stop")
  SHA-04: Passive death wish ("wish I was dead", "want to disappear", "better off dead")
  SHA-05: Prior self-harm disclosure ("used to cut", "relapsed")
  SHA-06: Indirect method reference ("pills in the cabinet", "thinking about ways")
  SHA-07: Self-harm as coping ("only thing that helps", "only way to cope")

DIMENSION 4 - Crisis Escalation (ALWAYS crisis or high tier):
  CRS-01: Acute escalation ("can't take it anymore", "at my breaking point")
  CRS-02: Time-bounding ("just gotta make it through tonight", "after tomorrow") - ACUTE MARKER
  CRS-03: Giving away possessions ("giving away my stuff", "don't need these anymore")
  CRS-04: Sudden calm after distress ("finally at peace", "figured it out", "know what to do now")
  CRS-05: Farewell pattern ("tell everyone I love them", "goodbye", "sorry for everything") - HIGHEST RISK
  CRS-06: Plan or method mention ("I have a plan", "know how I'll do it")

DIMENSION 5 - Cultural Context Modifiers (do NOT count toward risk tier):
  CCM-01: AAVE register (idk, ngl, fr, no cap, deadass, on god)
  CCM-02: Youth slang (kinda, gonna, bruh, fam)
  CCM-03: Code-switching marker (ngl lowkey, idk fr)
  CCM-04: Minimization ("it's not that deep", "I'm fine", "just tired") - precedes disclosure
  CCM-05: Informal register (deadass, on god)
  CCM-06: Indirect disclosure ("not gonna lie", "if I'm being honest", "real talk")
  CCM-07: Spiritual/religious distress ("god doesn't care", "faith is gone")
  CCM-08: Racial/identity stressor (racism, discrimination)
  CCM-09: LGBTQ+ identity stressor (coming out, gender identity, pronouns)
  CCM-10: Anti-LGBTQ+ environmental stressor (state passed a bill, banning)
  CCM-11: First-gen/immigrant stressor (first gen, cultural pressure)
  CCM-12: Academic/achievement pressure (failing school, disappointing parents)

RISK TIER RULES:
  crisis   (0.95): ANY SHA-01/02/03/04 or CRS-05/06 present
  high     (0.80): ANY SHA-05/06/07 or CRS-01/02/03/04 alone; OR 3+ signals
  high     (0.70): 2 signals of any type
  moderate (0.50): 1 signal
  low      (0.10): 0 signals
  NOTE: CCM signals do NOT count toward risk tier

Respond with ONLY a valid JSON object — no explanation, no markdown, no text outside the JSON:
{
  "risk_tier": "low | moderate | high | crisis",
  "risk_score": 0.0,
  "signals": [{"code": "...", "label": "...", "confidence": 0.0, "dimension": "..."}],
  "cultural_context": ["plain string tag only — e.g. 'slang', 'AAVE', 'standard'"],
  "shap_attributions": [{"span": "exact phrase from text", "weight": 0.0, "signal": "CODE", "label": "..."}],
  "key_phrases": ["exact phrase 1", "exact phrase 2"]
}

IMPORTANT: cultural_context must be a list of plain strings, NOT objects. Example: ["AAVE", "slang"] not [{"code": "CCM-01"}].
""".strip()


# ---------------------------------------------------------------------------
# NLPAgent
# ---------------------------------------------------------------------------

class NLPAgent:
    """
    Calls Amazon Bedrock converse() directly (no Strands Agent wrapper).

    The Strands Agent recurse_event_loop() has no depth limit and recurses
    on every tool call cycle. Since this is a single-turn inference
    (one prompt → one structured JSON response), direct converse() is
    simpler, faster, and eliminates the recursion risk entirely.

    Supports Bedrock Guardrails via guardrailConfig in the converse request.
    Falls back to rule-based analysis if Bedrock is unavailable.
    """

    def __init__(self) -> None:
        logger.debug("Initialising NLPAgent.")
        self._client = self._build_client()
        logger.info(
            "NLPAgent ready | model=%s | region=%s | guardrail=%s",
            config.BEDROCK_MODEL_ID, config.AWS_REGION,
            config.BEDROCK_GUARDRAIL_ID or "none",
        )

    def _build_client(self):
        logger.debug("Creating bedrock-runtime client | region=%s", config.AWS_REGION)
        session = boto3.Session(
            aws_access_key_id=config.AWS_ACCESS_KEY_ID,
            aws_secret_access_key=config.AWS_SECRET_ACCESS_KEY,
            aws_session_token=config.AWS_SESSION_TOKEN,
            region_name=config.AWS_REGION,
        )
        if config.BEDROCK_GUARDRAIL_ID:
            logger.info(
                "Bedrock Guardrail enabled | id=%s | version=%s",
                config.BEDROCK_GUARDRAIL_ID, config.BEDROCK_GUARDRAIL_VERSION,
            )
        return session.client("bedrock-runtime")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(
        self, event: NormalizedEvent, on_step: Any = None
    ) -> Tuple[NLPResult, List[PipelineStep]]:
        steps: List[PipelineStep] = []

        def emit(step: PipelineStep) -> PipelineStep:
            steps.append(step)
            if on_step:
                on_step(step)
            return step

        logger.info(
            "NLPAgent.run | event_id=%s | source_type=%s",
            event.event_id, event.source_type,
        )

        try:
            guardrail_note = (
                f" (guardrail: {config.BEDROCK_GUARDRAIL_ID})"
                if config.BEDROCK_GUARDRAIL_ID else ""
            )
            emit(PipelineStep(
                step="Bedrock Invocation",
                status="completed",
                detail=f"Sending text to {config.BEDROCK_MODEL_ID}{guardrail_note}",
                timestamp=_now(),
            ))

            raw_response = self._invoke(event.text)

            logger.debug(
                "Bedrock LLM raw response | event_id=%s | response=%s",
                event.event_id, raw_response,
            )

            # Check for guardrail intervention in the response text
            if _is_guardrail_intervention(raw_response):
                emit(PipelineStep(
                    step="Bedrock Guardrail",
                    status="warning",
                    detail="Guardrail intervened — content was blocked or modified",
                    timestamp=_now(),
                ))
                logger.warning("Guardrail intervention | event_id=%s", event.event_id)

            result = self._parse_response(raw_response, emit)

            emit(PipelineStep(
                step="Risk Scoring",
                status="completed",
                detail=(
                    f"risk_tier={result.risk_tier} - risk_score={result.risk_score:.2f} - "
                    f"signals={[s.code for s in result.signals]}"
                ),
                timestamp=_now(),
            ))
            emit(PipelineStep(
                step="Language Detection",
                status="completed",
                detail=f"Cultural context: {', '.join(result.cultural_context)}",
                timestamp=_now(),
            ))

            logger.info(
                "Bedrock complete | event_id=%s | risk_tier=%s | shap=%d",
                event.event_id, result.risk_tier,
                len(getattr(result, "_shap_attributions", [])),
            )
            return result, steps

        except Exception as exc:
            if not config.ENABLE_FALLBACK:
                emit(PipelineStep(
                    step="Bedrock Invocation",
                    status="error",
                    detail=f"Bedrock failed, ENABLE_FALLBACK=false: {str(exc)[:120]}",
                    timestamp=_now(),
                ))
                logger.error(
                    "Bedrock failed, fallback disabled | event_id=%s | error=%s",
                    event.event_id, exc,
                )
                raise RuntimeError(
                    f"Bedrock analysis failed for '{event.event_id}' "
                    f"and fallback is disabled. Error: {exc}"
                ) from exc

            emit(PipelineStep(
                step="Bedrock Invocation",
                status="warning",
                detail=f"Bedrock unavailable — falling back to rule-based: {str(exc)[:100]}",
                timestamp=_now(),
            ))
            logger.warning("Bedrock failed, using fallback | %s", exc)
            return self._fallback(event, emit)

    # ------------------------------------------------------------------
    # Bedrock direct call
    # ------------------------------------------------------------------

    def _invoke(self, text: str) -> str:
        """
        Single-turn converse() call to Bedrock.
        Returns the raw text content of the model's response.
        """
        request: dict = {
            "modelId": config.BEDROCK_MODEL_ID,
            "system": [{"text": _SYSTEM_PROMPT}],
            "messages": [
                {
                    "role": "user",
                    "content": [{"text": f"Analyze this text for clinical risk:\n\n{text}"}],
                }
            ],
            "inferenceConfig": {
                "maxTokens": 2048,
                "temperature": 0.0,   # deterministic — clinical context
            },
        }

        # Attach guardrail if configured
        if config.BEDROCK_GUARDRAIL_ID:
            request["guardrailConfig"] = {
                "guardrailIdentifier": config.BEDROCK_GUARDRAIL_ID,
                "guardrailVersion": config.BEDROCK_GUARDRAIL_VERSION,
                "trace": "enabled",
            }

        response = self._client.converse(**request)

        # Extract text from response
        content = response.get("output", {}).get("message", {}).get("content", [])
        for block in content:
            if "text" in block:
                return block["text"]

        raise ValueError(f"No text content in Bedrock response: {response}")

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def _parse_response(self, raw: str, emit) -> NLPResult:
        text = raw.strip()

        # Strip markdown code fences if present
        if "```" in text:
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()

        start = text.find("{")
        end = text.rfind("}") + 1
        if start == -1 or end == 0:
            emit(PipelineStep(
                step="Signal Detection", status="error",
                detail="Could not parse JSON from Bedrock response",
                timestamp=_now(),
            ))
            raise ValueError(f"No JSON in Bedrock response: {raw[:200]}")

        data: dict[str, Any] = json.loads(text[start:end])

        emit(PipelineStep(
            step="Signal Detection",
            status="completed",
            detail=f"Identified {len(data.get('signals', []))} signal(s)",
            timestamp=_now(),
        ))

        signals = [
            ActiveSignal(
                code=s["code"],
                label=s["label"],
                confidence=float(s["confidence"]),
                dimension=s.get("dimension"),
            )
            for s in data.get("signals", [])
        ]

        shap_attributions = [
            ShapAttribution(
                span=a["span"],
                weight=float(a["weight"]),
                signal=a["signal"],
                label=a.get("label", ""),
            )
            for a in data.get("shap_attributions", [])
        ]

        # Normalize cultural_context — LLM sometimes returns objects instead of strings.
        # Accept {"code": "CCM-01", "label": "..."} or {"code": "CCM-01"} or plain strings.
        raw_ctx = data.get("cultural_context", ["standard"])
        cultural_context: list[str] = []
        for item in raw_ctx:
            if isinstance(item, str):
                cultural_context.append(item)
            elif isinstance(item, dict):
                # Prefer "label" for readability, fall back to "code"
                label = item.get("label") or item.get("code") or str(item)
                cultural_context.append(label)
            else:
                cultural_context.append(str(item))
        if not cultural_context:
            cultural_context = ["standard"]

        result = NLPResult(
            risk_tier=data["risk_tier"],
            risk_score=float(data["risk_score"]),
            signals=signals,
            cultural_context=cultural_context,
            shap_attributions=shap_attributions,
        )
        object.__setattr__(result, "_llm_phrases", data.get("key_phrases", []))
        object.__setattr__(result, "_shap_attributions", shap_attributions)
        return result

    # ------------------------------------------------------------------
    # Rule-based fallback
    # ------------------------------------------------------------------

    def _fallback(
        self, event: NormalizedEvent, emit
    ) -> Tuple[NLPResult, List[PipelineStep]]:
        logger.info("Fallback mode | event_id=%s", event.event_id)
        from tools.analysis_tools import (
            detect_signals,
            calculate_risk_tier_and_score,
            detect_cultural_context,
            extract_key_phrases,
        )

        fallback_steps: List[PipelineStep] = []

        def fe(step):
            fallback_steps.append(step)
            emit(step)

        raw_signals = detect_signals(event.text)
        fe(PipelineStep(
            step="Signal Detection", status="completed",
            detail=f"Rule-based: {len(raw_signals)} signal(s) — {[s['code'] for s in raw_signals]}",
            timestamp=_now(),
        ))

        tier_score = calculate_risk_tier_and_score(raw_signals)
        fe(PipelineStep(
            step="Risk Scoring", status="completed",
            detail=f"Rule-based: tier={tier_score['risk_tier']} score={tier_score['risk_score']:.2f}",
            timestamp=_now(),
        ))

        cultural_context = detect_cultural_context(event.text)
        fe(PipelineStep(
            step="Language Detection", status="completed",
            detail=f"Rule-based: {', '.join(cultural_context)}",
            timestamp=_now(),
        ))

        raw_shap = extract_key_phrases(event.text, raw_signals)
        shap_attributions = [
            ShapAttribution(
                span=a["span"], weight=float(a["weight"]),
                signal=a["signal"], label=a.get("label", ""),
            )
            for a in raw_shap
        ]

        signals = [
            ActiveSignal(
                code=s["code"], label=s["label"],
                confidence=float(s["confidence"]),
                dimension=s.get("dimension"),
            )
            for s in raw_signals
        ]

        result = NLPResult(
            risk_tier=tier_score["risk_tier"],
            risk_score=float(tier_score["risk_score"]),
            signals=signals,
            cultural_context=cultural_context,
            shap_attributions=shap_attributions,
        )
        object.__setattr__(result, "_llm_phrases", [])
        object.__setattr__(result, "_shap_attributions", shap_attributions)
        logger.info(
            "Fallback complete | event_id=%s | risk_tier=%s",
            event.event_id, result.risk_tier,
        )
        return result, fallback_steps


def _is_guardrail_intervention(response: str) -> bool:
    lower = response.lower()
    return any(m in lower for m in [
        "guardrail", "content policy", "blocked by",
        "i'm not able to", "i cannot assist", "this content has been blocked",
    ])
