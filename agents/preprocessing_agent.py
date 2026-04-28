"""
preprocessing_agent.py - Validates, detects input type, and normalizes events.
"""

from __future__ import annotations

from typing import Any, Dict

from pydantic import ValidationError

from models.schemas import (
    AssessmentEvent,
    ChatEvent,
    JournalEvent,
    NormalizedEvent,
    PeerPostEvent,
)


class PreprocessingAgent:
    """
    Responsible for:
    1. Detecting which of the 4 input schemas the raw payload matches.
    2. Validating consent_active — raises ValueError if false.
    3. Normalizing to a single NormalizedEvent for downstream agents.
    """

    # Ordered by specificity (most unique fields first)
    _SCHEMA_MAP = [
        ("assessment", AssessmentEvent, "response_text"),
        ("peer-post",  PeerPostEvent,   "group_id"),
        ("journal",    JournalEvent,    "mood_score"),
        ("chat",       ChatEvent,       "session_id"),
    ]

    def run(self, raw: Dict[str, Any]) -> NormalizedEvent:
        """
        Entry point. Returns a NormalizedEvent or raises on validation failure.
        """
        source_type, parsed = self._detect_and_parse(raw)
        self._check_consent(parsed)
        return self._normalize(source_type, parsed)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _detect_and_parse(self, raw: Dict[str, Any]):
        """
        Try each schema in order. The first one that validates successfully
        and whose discriminator field is present wins.
        """
        for source_type, schema_cls, discriminator in self._SCHEMA_MAP:
            if discriminator in raw:
                try:
                    parsed = schema_cls(**raw)
                    return source_type, parsed
                except ValidationError as exc:
                    raise ValueError(
                        f"Payload looks like '{source_type}' but failed "
                        f"validation: {exc}"
                    ) from exc

        # Fallback: try all schemas without discriminator check
        for source_type, schema_cls, _ in self._SCHEMA_MAP:
            try:
                parsed = schema_cls(**raw)
                return source_type, parsed
            except ValidationError:
                continue

        raise ValueError(
            "Payload does not match any supported input schema "
            "(peer-post, journal, chat, assessment)."
        )

    def _check_consent(self, parsed) -> None:
        if not parsed.consent_active:
            raise PermissionError(
                f"consent_active is False for event '{parsed.event_id}'. "
                "Processing halted."
            )

    def _normalize(self, source_type: str, parsed) -> NormalizedEvent:
        # AssessmentEvent uses response_text; all others use text
        text = getattr(parsed, "text", None) or getattr(
            parsed, "response_text", ""
        )
        return NormalizedEvent(
            event_id=parsed.event_id,
            member_token=parsed.member_token,
            source_type=source_type,
            text=text,
            timestamp=parsed.timestamp,
        )
