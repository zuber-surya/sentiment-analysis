"""
action_agent.py - Maps risk tier to a recommended clinical action.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_ACTION_MAP = {
    "low":      "monitor",
    "moderate": "schedule_followup",
    "high":     "urgent_review",
    "crisis":   "immediate_crisis_protocol",
}


class ActionAgent:
    """
    Responsible for mapping a risk_tier string to a recommended_action string.
    """

    def run(self, risk_tier: str) -> str:
        logger.debug("ActionAgent.run | risk_tier=%s", risk_tier)
        action = _ACTION_MAP.get(risk_tier)
        if action is None:
            logger.error("Unknown risk_tier received | risk_tier=%s | valid=%s",
                         risk_tier, list(_ACTION_MAP.keys()))
            raise ValueError(
                f"Unknown risk_tier '{risk_tier}'. "
                f"Expected one of: {list(_ACTION_MAP.keys())}"
            )
        logger.info("Action resolved | risk_tier=%s | action=%s", risk_tier, action)
        return action
