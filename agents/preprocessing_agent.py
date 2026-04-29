"""
preprocessing_agent.py - Validates, detects input type, normalizes events,
                         and emits pipeline log steps.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

from pydantic import ValidationError

from models.schemas import (
    AssessmentEvent,
    ChatEvent,
    JournalEvent,
    NormalizedEvent,
    PeerPostEvent,
    PipelineStep,
)

logger = logging.getLogger(__name__)

# PII detection patterns
_PII_PATTERNS = {
    "email":       re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"),
    "phone":       re.compile(r"\b(\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "ssn":         re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13}|6(?:011|5[0-9]{2})[0-9]{12})\b"),
    "name":        re.compile(
        r"\b(?:my name is|i am|i'm|call me|this is)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})\b",
        re.IGNORECASE,
    ),
}

# Chunking threshold (characters)
_CHUNK_THRESHOLD = 512


class PreprocessingAgent:
    """
    Responsible for:
    1. Detecting which of the 4 input schemas the raw payload matches.
    2. Validating consent_active — raises PermissionError if false.
    3. Normalizing to a single NormalizedEvent for downstream agents.
    4. Emitting detailed PipelineStep log entries for each activity.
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

        # ── Step 3: PII detection ──────────────────────────────────────
        text = getattr(parsed, "text", None) or getattr(parsed, "response_text", "")
        self._detect_pii(text, steps, emit)

        # ── Step 4: Text normalization ─────────────────────────────────
        normalized_text = self._normalize_text(text, steps, emit)

        # ── Step 5: Chunking check ─────────────────────────────────────
        self._check_chunking(normalized_text, steps, emit)

        # ── Step 6: Tokenization ───────────────────────────────────────
        self._tokenize(normalized_text, steps, emit)

        # ── Step 7: Add metadata ───────────────────────────────────────
        org_id = getattr(parsed, "org_id", "unknown")
        self._add_metadata(source_type, org_id, parsed.timestamp, steps, emit)

        normalized = NormalizedEvent(
            event_id=parsed.event_id,
            member_token=parsed.member_token,
            source_type=source_type,
            text=normalized_text,
            timestamp=parsed.timestamp,
        )

        logger.debug("Preprocessing complete | event_id=%s | steps=%d", event_id, len(steps))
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

    def _detect_pii(self, text: str, steps: List[PipelineStep], emit) -> None:
        found = []
        for pii_type, pattern in _PII_PATTERNS.items():
            if pattern.search(text):
                found.append(pii_type)
        if found:
            emit(PipelineStep(
                step="PII Detection",
                status="warning",
                detail=f"Potential PII detected: {', '.join(found)} — flagged for review",
                timestamp=_now(),
            ))
        else:
            emit(PipelineStep(
                step="PII Detection",
                status="completed",
                detail="No PII patterns detected (email, phone, SSN)",
                timestamp=_now(),
            ))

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
