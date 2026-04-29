"""
explainability_agent.py - Extracts key phrases that triggered each signal.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from models.schemas import ActiveSignal, NormalizedEvent
from tools.analysis_tools import extract_key_phrases

logger = logging.getLogger(__name__)


class ExplainabilityAgent:
    """
    Responsible for producing human-readable explanation strings.

    Primary path:  uses key_phrases already extracted by the Strands Agent.
    Fallback path: calls extract_key_phrases directly via regex.
    """

    def run(
        self,
        event: NormalizedEvent,
        signals: List[ActiveSignal],
        llm_phrases: Optional[List[str]] = None,
    ) -> List[str]:
        logger.info("ExplainabilityAgent.run | event_id=%s | signals=%s | llm_phrases=%s",
                    event.event_id, [s.code for s in signals], llm_phrases)

        if not signals:
            logger.info("No signals detected — returning default message | event_id=%s",
                        event.event_id)
            return ["No risk indicators detected in the provided text."]

        if llm_phrases:
            logger.debug("Using LLM-extracted phrases | event_id=%s | phrases=%s",
                         event.event_id, llm_phrases)
            phrases = llm_phrases
        else:
            logger.debug("LLM phrases unavailable — falling back to regex extraction | "
                         "event_id=%s", event.event_id)
            raw_signals = [
                {"code": s.code, "label": s.label, "confidence": s.confidence}
                for s in signals
            ]
            phrases = extract_key_phrases(event.text, raw_signals)
            logger.debug("Regex-extracted phrases | event_id=%s | phrases=%s",
                         event.event_id, phrases)

        signal_labels = {s.code: s.label for s in signals}
        first_label = next(iter(signal_labels.values()), "Unknown")

        explanations = [f'[{first_label}] "{phrase}"' for phrase in phrases]

        if not explanations:
            explanations = [f'Matched text: "{event.text[:80]}"']
            logger.warning("No phrases extracted — using raw text fallback | event_id=%s",
                           event.event_id)

        logger.info("Explanations built | event_id=%s | count=%d | explanations=%s",
                    event.event_id, len(explanations), explanations)
        return explanations
