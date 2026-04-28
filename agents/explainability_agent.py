"""
explainability_agent.py - Extracts key phrases that triggered each signal.
"""

from __future__ import annotations

from typing import List

from models.schemas import ActiveSignal, NormalizedEvent
from tools.analysis_tools import extract_key_phrases


class ExplainabilityAgent:
    """
    Responsible for:
    - Extracting the exact phrases from the source text that triggered signals
    - Providing human-readable explanation strings for the output
    """

    def run(
        self,
        event: NormalizedEvent,
        signals: List[ActiveSignal],
    ) -> List[str]:
        """
        Returns a list of key phrases extracted from the event text
        that correspond to the detected signals.
        """
        if not signals:
            return ["No risk indicators detected in the provided text."]

        phrases = extract_key_phrases(event.text, signals)

        # Prefix each phrase with its signal label for clarity
        signal_labels = {s.code: s.label for s in signals}
        explanations: List[str] = []

        for phrase in phrases:
            # Find which signal this phrase belongs to
            label = self._match_label(phrase, event.text, signal_labels)
            explanations.append(f'[{label}] "{phrase}"')

        return explanations if explanations else [f'Matched text: "{event.text[:80]}"']

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _match_label(
        self,
        phrase: str,
        original_text: str,
        signal_labels: dict,
    ) -> str:
        """
        Best-effort: return the first signal label. In a production system
        this would do per-phrase attribution.
        """
        if signal_labels:
            return next(iter(signal_labels.values()))
        return "Unknown"
