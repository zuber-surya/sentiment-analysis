"""
action_agent.py - Maps risk tier to a recommended clinical action.
"""

from __future__ import annotations

_ACTION_MAP = {
    "low":      "monitor",
    "moderate": "schedule_followup",
    "high":     "urgent_review",
    "crisis":   "immediate_crisis_protocol",
}


class ActionAgent:
    """
    Responsible for:
    - Mapping a risk_tier string to a recommended_action string
    """

    def run(self, risk_tier: str) -> str:
        action = _ACTION_MAP.get(risk_tier)
        if action is None:
            raise ValueError(
                f"Unknown risk_tier '{risk_tier}'. "
                f"Expected one of: {list(_ACTION_MAP.keys())}"
            )
        return action
