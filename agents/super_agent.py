"""
super_agent.py - Orchestrates the full multi-agent risk analysis pipeline.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from agents.action_agent import ActionAgent
from agents.explainability_agent import ExplainabilityAgent
from agents.nlp_agent import NLPAgent
from agents.preprocessing_agent import PreprocessingAgent
from models.schemas import RiskAnalysisOutput


class SuperAgent:
    """
    Entry point for the risk analysis pipeline.

    Pipeline order:
      1. PreprocessingAgent  → validate, detect type, normalize
      2. NLPAgent            → detect signals, compute tier/score
      3. ExplainabilityAgent → extract key phrases
      4. ActionAgent         → map tier to recommended action
      5. Assemble            → build RiskAnalysisOutput
    """

    def __init__(self) -> None:
        self._preprocessing = PreprocessingAgent()
        self._nlp = NLPAgent()
        self._explainability = ExplainabilityAgent()
        self._action = ActionAgent()

    def run(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        """
        Accepts a raw event dict, runs the full pipeline, and returns
        the final risk analysis as a plain dict (JSON-serializable).

        Raises:
            PermissionError: if consent_active is False
            ValueError:      if the payload is invalid or unrecognized
        """
        # Step 1 — Preprocess
        normalized = self._preprocessing.run(raw)

        # Step 2 — NLP analysis
        nlp_result = self._nlp.run(normalized)

        # Step 3 — Explainability
        explanation = self._explainability.run(normalized, nlp_result.signals)

        # Step 4 — Action mapping
        recommended_action = self._action.run(nlp_result.risk_tier)

        # Step 5 — Assemble output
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
                "timestamp": normalized.timestamp,
            },
        )

        return json.loads(output.model_dump_json())
