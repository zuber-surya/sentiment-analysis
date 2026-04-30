"""
preprocessing_agent.py - Validates, detects input type, normalizes events,
                         and emits pipeline log steps.

Phase 2: PII is now actively redacted (not just flagged).
Phase 3: Language detection added — sets lang_uncertain on NormalizedEvent.
Phase 8: Bedrock Guardrail PII redaction — applied before text reaches the LLM.
         Falls back to regex redaction if guardrail is not configured or unavailable.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import boto3
from pydantic import ValidationError

import config
from models.schemas import (
    AssessmentEvent,
    ChatEvent,
    JournalEvent,
    NormalizedEvent,
    PeerPostEvent,
    PipelineStep,
)

logger = logging.getLogger(__name__)

# Try to import langdetect — graceful fallback if not installed
try:
    from langdetect import detect, DetectorFactory
    from langdetect.lang_detect_exception import LangDetectException
    DetectorFactory.seed = 42  # reproducible results
    _LANGDETECT_AVAILABLE = True
except ImportError:
    _LANGDETECT_AVAILABLE = False
    logger.warning("langdetect not installed — language detection will be skipped. "
                   "Run: pip install langdetect")

# PII detection + redaction patterns
_PII_PATTERNS = {
    "email":       re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"),
    "phone":       re.compile(r"\b(\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "ssn":         re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13}|6(?:011|5[0-9]{2})[0-9]{12})\b")
}

# Replacement tokens for each PII type
_PII_REPLACEMENTS = {
    "email":       "[REDACTED-EMAIL]",
    "phone":       "[REDACTED-PHONE]",
    "ssn":         "[REDACTED-SSN]",
    "credit_card": "[REDACTED-CARD]",
    "name":        "[REDACTED-NAME]",
}


def _redact_names(text: str) -> tuple[str, bool]:
    """
    Redact name patterns with post-match uppercase validation.
    Returns (redacted_text, was_redacted).
    All words in the captured name must start with an actual uppercase letter —
    this prevents 'I am feeling low' from matching while 'I am John Smith' does.
    Trailing lowercase words captured by the greedy quantifier are trimmed off.
    """
    pattern = _PII_PATTERNS["name"]
    found = False
    result = text

    for m in reversed(list(pattern.finditer(text))):
        words = m.group(1).split()
        # Keep only the leading run of Title Case words
        title_words = []
        for w in words:
            if w[0].isupper():
                title_words.append(w)
            else:
                break  # stop at first non-Title-Case word

        if not title_words:
            continue  # nothing valid captured

        found = True
        name_str = " ".join(title_words)
        # Replace only the name portion (group 1 start), not the whole match
        name_start = m.start(1)
        name_end = name_start + len(name_str)
        result = result[:name_start] + "[REDACTED-NAME]" + result[name_end:]

    return result, found

# Chunking threshold (characters)
_CHUNK_THRESHOLD = 512


class PreprocessingAgent:
    """
    Responsible for:
    1. Detecting which of the 4 input schemas the raw payload matches.
    2. Validating consent_active — raises PermissionError if false.
    3. Language detection — sets lang_uncertain flag.
    4. PII detection AND redaction.
    5. Normalizing to a single NormalizedEvent for downstream agents.
    6. Emitting detailed PipelineStep log entries for each activity.
    """

    _SCHEMA_MAP = [
        ("assessment", AssessmentEvent, "response_text"),
        ("peer-post",  PeerPostEvent,   "group_id"),
        ("journal",    JournalEvent,    "mood_score"),
        ("chat",       ChatEvent,       "session_id"),
    ]

    def run(self, raw: Dict[str, Any], on_step: Any = None) -> Tuple[NormalizedEvent, List[PipelineStep]]:
        """
        Returns (NormalizedEvent, List[PipelineStep]).
        on_step(step) is called immediately after each step is emitted.
        """
        steps: List[PipelineStep] = []

        def emit(step: PipelineStep) -> PipelineStep:
            steps.append(step)
            if on_step:
                on_step(step)
            return step

        event_id = raw.get("event_id", "<unknown>")
        logger.debug("PreprocessingAgent.run | event_id=%s", event_id)

        # ── Step 1: Schema validation ──────────────────────────────────
        source_type, parsed = self._detect_and_parse(raw, steps, emit)
        logger.info("Input type detected | event_id=%s | source_type=%s", event_id, source_type)

        # ── Step 2: Consent re-check ───────────────────────────────────
        self._check_consent(parsed, steps, emit)

        # ── Step 3: Language detection ─────────────────────────────────
        text = getattr(parsed, "text", None) or getattr(parsed, "response_text", "")
        lang_uncertain = self._detect_language(text, steps, emit)

        # ── Step 4: PII detection + redaction ─────────────────────────
        text = self._detect_pii(text, steps, emit)

        # ── Step 5: Text normalization ─────────────────────────────────
        normalized_text = self._normalize_text(text, steps, emit)

        # ── Step 6: Chunking check ─────────────────────────────────────
        self._check_chunking(normalized_text, steps, emit)

        # ── Step 7: Tokenization ───────────────────────────────────────
        self._tokenize(normalized_text, steps, emit)

        # ── Step 8: Add metadata ───────────────────────────────────────
        org_id = getattr(parsed, "org_id", "unknown")
        self._add_metadata(source_type, org_id, parsed.timestamp, steps, emit)

        normalized = NormalizedEvent(
            event_id=parsed.event_id,
            member_token=parsed.member_token,
            source_type=source_type,
            text=normalized_text,
            timestamp=parsed.timestamp,
            lang_uncertain=lang_uncertain,
        )

        logger.debug("Preprocessing complete | event_id=%s | steps=%d | lang_uncertain=%s",
                     event_id, len(steps), lang_uncertain)
        return normalized, steps

    # ------------------------------------------------------------------
    # Pipeline steps
    # ------------------------------------------------------------------

    def _detect_and_parse(self, raw: Dict[str, Any], steps: List[PipelineStep], emit):
        event_id = raw.get("event_id", "<unknown>")
        for source_type, schema_cls, discriminator in self._SCHEMA_MAP:
            if discriminator in raw:
                try:
                    parsed = schema_cls(**raw)
                    emit(PipelineStep(
                        step="Schema Validation",
                        status="completed",
                        detail=f"Payload matched '{source_type}' schema via discriminator '{discriminator}'",
                        timestamp=_now(),
                    ))
                    logger.debug("Schema validation passed | source_type=%s", source_type)
                    return source_type, parsed
                except ValidationError as exc:
                    emit(PipelineStep(
                        step="Schema Validation",
                        status="error",
                        detail=f"Schema '{source_type}' validation failed: {exc.error_count()} error(s)",
                        timestamp=_now(),
                    ))
                    logger.error("Schema validation failed | source_type=%s | errors=%s",
                                 source_type, exc.errors())
                    raise ValueError(
                        f"Payload looks like '{source_type}' but failed validation: {exc}"
                    ) from exc

        for source_type, schema_cls, _ in self._SCHEMA_MAP:
            try:
                parsed = schema_cls(**raw)
                emit(PipelineStep(
                    step="Schema Validation",
                    status="completed",
                    detail=f"Payload matched '{source_type}' schema via fallback detection",
                    timestamp=_now(),
                ))
                return source_type, parsed
            except ValidationError:
                continue

        emit(PipelineStep(
            step="Schema Validation",
            status="error",
            detail="Payload did not match any supported schema",
            timestamp=_now(),
        ))
        raise ValueError("Payload does not match any supported input schema.")

    def _check_consent(self, parsed, steps: List[PipelineStep], emit) -> None:
        if not parsed.consent_active:
            emit(PipelineStep(
                step="Consent Re-check",
                status="error",
                detail=f"consent_active=False for event '{parsed.event_id}' — processing blocked",
                timestamp=_now(),
            ))
            raise PermissionError(
                f"consent_active is False for event '{parsed.event_id}'. Processing halted."
            )
        emit(PipelineStep(
            step="Consent Re-check",
            status="completed",
            detail="consent_active=True — member consent confirmed",
            timestamp=_now(),
        ))

    def _detect_language(self, text: str, steps: List[PipelineStep], emit) -> bool:
        """
        Detect language of the text. Returns True if lang_uncertain (non-English
        or low-confidence English), False otherwise.
        """
        try:
            from langdetect import detect_langs, LangDetectException  # type: ignore
            try:
                langs = detect_langs(text)
                top = langs[0]
                if top.lang != "en" or top.prob < 0.90:
                    emit(PipelineStep(
                        step="Language Detection",
                        status="warning",
                        detail=(
                            f"Language detected: {top.lang} (confidence {top.prob:.2f}) "
                            "— flagged as lang_uncertain"
                        ),
                        timestamp=_now(),
                    ))
                    return True  # lang_uncertain
                else:
                    emit(PipelineStep(
                        step="Language Detection",
                        status="completed",
                        detail=f"Language: English (confidence {top.prob:.2f})",
                        timestamp=_now(),
                    ))
                    return False
            except LangDetectException:
                emit(PipelineStep(
                    step="Language Detection",
                    status="warning",
                    detail="Language detection failed — proceeding with uncertainty flag",
                    timestamp=_now(),
                ))
                return True
        except ImportError:
            # langdetect not installed — skip gracefully
            emit(PipelineStep(
                step="Language Detection",
                status="skipped",
                detail="langdetect not installed — language detection skipped",
                timestamp=_now(),
            ))
            return False

    def _detect_pii(self, text: str, steps: List[PipelineStep], emit) -> str:
        """
        Redact PII from text using Bedrock Guardrails (primary) with regex fallback.

        Bedrock Guardrails PII redaction is applied first when BEDROCK_GUARDRAIL_ID
        is configured — it covers a much broader set of PII types than regex alone
        (names, addresses, dates of birth, national IDs, financial info, etc.).

        Regex patterns run afterwards as a safety net to catch anything that slipped
        through or when the guardrail is not configured.
        """
        # ── Primary: Bedrock Guardrail apply_guardrail ─────────────────
        if config.BEDROCK_GUARDRAIL_ID:
            text, guardrail_used = self._apply_guardrail_pii(text, steps, emit)
        else:
            guardrail_used = False
            emit(PipelineStep(
                step="PII Detection (Guardrail)",
                status="skipped",
                detail="BEDROCK_GUARDRAIL_ID not set — skipping Bedrock Guardrail PII scan",
                timestamp=_now(),
            ))

        # ── Secondary: regex safety net ────────────────────────────────
        found = []
        redacted = text
        for pii_type, pattern in _PII_PATTERNS.items():
            if pii_type == "name":
                # Name uses post-match uppercase validation to avoid false positives
                redacted, was_found = _redact_names(redacted)
                if was_found:
                    found.append("name")
            elif pattern.search(redacted):
                found.append(pii_type)
                redacted = pattern.sub(_PII_REPLACEMENTS[pii_type], redacted)

        if found:
            emit(PipelineStep(
                step="PII Detection (Regex)",
                status="warning",
                detail=f"Regex safety net caught additional PII: {', '.join(found)}",
                timestamp=_now(),
            ))
            logger.info("Regex PII redacted | types=%s", found)
        else:
            emit(PipelineStep(
                step="PII Detection (Regex)",
                status="completed",
                detail="Regex safety net: no additional PII detected",
                timestamp=_now(),
            ))

        return redacted

    def _apply_guardrail_pii(self, text: str, steps: List[PipelineStep], emit) -> Tuple[str, bool]:
        """
        Call Bedrock apply_guardrail API to redact PII.
        Returns (redacted_text, success_bool).

        The apply_guardrail API applies the guardrail's sensitive information
        policy independently of any model invocation — ideal for preprocessing.
        """
        try:
            client = boto3.client(
                "bedrock-runtime",
                aws_access_key_id=config.AWS_ACCESS_KEY_ID,
                aws_secret_access_key=config.AWS_SECRET_ACCESS_KEY,
                aws_session_token=config.AWS_SESSION_TOKEN,
                region_name=config.AWS_REGION,
            )
            response = client.apply_guardrail(
                guardrailIdentifier=config.BEDROCK_GUARDRAIL_ID,
                guardrailVersion=config.BEDROCK_GUARDRAIL_VERSION,
                source="INPUT",
                content=[{"text": {"text": text}}],
            )

            action = response.get("action", "NONE")
            outputs = response.get("outputs", [])
            assessments = response.get("assessments", [])

            # Full raw response logged at DEBUG so it's visible with LOG_LEVEL=DEBUG
            logger.debug(
                "Guardrail full response | action=%s | outputs=%s | assessments=%s",
                action,
                outputs,
                assessments,
            )

            # Extract redacted text from outputs.
            # outputs[0]["text"] is a plain string (may have a trailing newline — strip it).
            # outputs is only populated when action == "GUARDRAIL_INTERVENED".
            redacted_text = text
            if outputs and isinstance(outputs[0], dict):
                redacted_text = outputs[0].get("text", text).strip()

            # Collect PII entity details from assessments for the pipeline log.
            # assessments is always present regardless of action.
            pii_count = 0
            pii_types_found = []
            for assessment in assessments:
                sensitive_info = assessment.get("sensitiveInformationPolicy", {})
                for entity in sensitive_info.get("piiEntities", []):
                    # action field on each entity: "ANONYMIZED" | "BLOCKED" | "NONE"
                    if entity.get("action") in ("ANONYMIZED", "BLOCKED"):
                        pii_count += 1
                        pii_types_found.append(entity.get("type", "UNKNOWN"))
                for regex_match in sensitive_info.get("regexes", []):
                    if regex_match.get("action") in ("ANONYMIZED", "BLOCKED"):
                        pii_count += 1
                        pii_types_found.append(regex_match.get("name", "REGEX"))

            logger.debug(
                "Guardrail PII assessment | pii_count=%d | types=%s",
                pii_count, pii_types_found,
            )

            if action == "GUARDRAIL_INTERVENED" or pii_count > 0:
                emit(PipelineStep(
                    step="PII Detection (Guardrail)",
                    status="warning",
                    detail=(
                        f"Bedrock Guardrail redacted {pii_count} PII entity/entities "
                        f"[{', '.join(set(pii_types_found)) or 'unknown types'}] "
                        f"(guardrail={config.BEDROCK_GUARDRAIL_ID}) | "
                        f"redacted_text={redacted_text[:120]}"
                    ),
                    timestamp=_now(),
                ))
                logger.info(
                    "Guardrail PII redaction | count=%d | types=%s | action=%s | "
                    "guardrail=%s | redacted_text=%s",
                    pii_count, pii_types_found, action,
                    config.BEDROCK_GUARDRAIL_ID, redacted_text[:200],
                )
            else:
                emit(PipelineStep(
                    step="PII Detection (Guardrail)",
                    status="completed",
                    detail=(
                        f"Bedrock Guardrail scan complete — no PII detected "
                        f"(action={action}, guardrail={config.BEDROCK_GUARDRAIL_ID})"
                    ),
                    timestamp=_now(),
                ))
                logger.info(
                    "Guardrail scan clean | action=%s | guardrail=%s | text=%s",
                    action, config.BEDROCK_GUARDRAIL_ID, text[:120],
                )

            return redacted_text, True

        except Exception as exc:
            logger.warning(
                "Bedrock Guardrail PII scan failed — falling back to regex only | "
                "guardrail=%s | error=%s",
                config.BEDROCK_GUARDRAIL_ID, exc,
            )
            emit(PipelineStep(
                step="PII Detection (Guardrail)",
                status="warning",
                detail=(
                    f"Guardrail call failed (guardrail={config.BEDROCK_GUARDRAIL_ID}) "
                    f"— falling back to regex: {str(exc)[:120]}"
                ),
                timestamp=_now(),
            ))
            return text, False

    def _normalize_text(self, text: str, steps: List[PipelineStep], emit) -> str:
        original_len = len(text)
        normalized = re.sub(r"[ \t]+", " ", text.strip())
        normalized = normalized.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
        normalized = normalized.replace("\u2014", "--").replace("\u2013", "-")
        changes = []
        if len(normalized) != original_len:
            changes.append(f"whitespace trimmed ({original_len} to {len(normalized)} chars)")
        if normalized != text.strip():
            changes.append("unicode characters normalized")
        detail = "Text normalized: " + (", ".join(changes) if changes else "no changes required")
        emit(PipelineStep(step="Text Normalization", status="completed", detail=detail, timestamp=_now()))
        return normalized

    def _check_chunking(self, text: str, steps: List[PipelineStep], emit) -> None:
        char_count = len(text)
        if char_count > _CHUNK_THRESHOLD:
            chunks = (char_count // _CHUNK_THRESHOLD) + 1
            emit(PipelineStep(
                step="Chunking",
                status="warning",
                detail=f"Text length {char_count} chars exceeds threshold ({_CHUNK_THRESHOLD}). "
                       f"Would split into ~{chunks} chunks in production.",
                timestamp=_now(),
            ))
        else:
            emit(PipelineStep(
                step="Chunking",
                status="completed",
                detail=f"Text length {char_count} chars is within threshold — no chunking required",
                timestamp=_now(),
            ))

    def _tokenize(self, text: str, steps: List[PipelineStep], emit) -> None:
        words = text.split()
        word_count = len(words)
        char_count = len(text)
        est_tokens = max(1, int(word_count / 0.75))
        emit(PipelineStep(
            step="Tokenization",
            status="completed",
            detail=f"{word_count} words - {char_count} chars - ~{est_tokens} estimated tokens",
            timestamp=_now(),
        ))

    def _add_metadata(self, source_type: str, org_id: str, timestamp: str,
                      steps: List[PipelineStep], emit) -> None:
        emit(PipelineStep(
            step="Metadata Assembly",
            status="completed",
            detail=f"source_type={source_type} - org_id={org_id} - event_timestamp={timestamp}",
            timestamp=_now(),
        ))

    def _normalize(self, source_type: str, parsed) -> NormalizedEvent:
        text = getattr(parsed, "text", None) or getattr(parsed, "response_text", "")
        return NormalizedEvent(
            event_id=parsed.event_id,
            member_token=parsed.member_token,
            source_type=source_type,
            text=text,
            timestamp=parsed.timestamp,
        )


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3] + "Z"
