"""
nlp_agent.py - Detects clinical risk signals and computes risk tier/score.
"""

from __future__ import annotations

from models.schemas import NLPResult, NormalizedEvent
from tools.analysis_tools import (
    calculate_risk_tier_and_score,
    detect_cultural_context,
    detect_signals,
)


class NLPAgent:
    """
    Responsible for:
    - Detecting risk signals (hopelessness, isolation, self-harm)
    - Computing risk_tier and risk_score via heuristic rules
    - Tagging cultural / linguistic context
    """

    def run(self, event: NormalizedEvent) -> NLPResult:
        signals = detect_signals(event.text)
        risk_tier, risk_score = calculate_risk_tier_and_score(signals)
        cultural_context = detect_cultural_context(event.text)

        return NLPResult(
            risk_tier=risk_tier,
            risk_score=risk_score,
            signals=signals,
            cultural_context=cultural_context,
        )
