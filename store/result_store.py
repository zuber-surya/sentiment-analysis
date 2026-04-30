"""
store/result_store.py - In-memory result store for inference outputs.
Interface is designed to be drop-in replaceable with PostgreSQL/RDS.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# In-memory storage: member_token -> list of result dicts (newest last)
_store: Dict[str, List[dict]] = defaultdict(list)

# Review actions: event_id -> review action dict
_reviews: Dict[str, dict] = {}


def save_result(result: dict) -> None:
    """
    Persist an inference result keyed by member_token.
    Keeps the last 200 results per member.
    """
    member_token = result.get("member_token", "unknown")
    _store[member_token].append(result)
    # Cap at 200 per member
    if len(_store[member_token]) > 200:
        _store[member_token] = _store[member_token][-200:]
    logger.debug("Result saved | member=%s | risk_tier=%s | total_stored=%d",
                 member_token, result.get("risk_tier"), len(_store[member_token]))


def get_member_results(
    member_token: str,
    since: Optional[str] = None,
    source_type: Optional[str] = None,
    limit: int = 50,
) -> List[dict]:
    """
    Retrieve inference results for a member.

    Args:
        member_token: Pseudonymized member identifier
        since:        ISO-8601 timestamp — only return results after this time
        source_type:  Filter by source (peer-post, journal, chat, assessment)
        limit:        Max results to return (max 200)

    Returns:
        List of result dicts, newest first
    """
    results = list(reversed(_store.get(member_token, [])))

    if since:
        results = [r for r in results
                   if r.get("metadata", {}).get("timestamp", "") >= since]

    if source_type:
        results = [r for r in results
                   if r.get("metadata", {}).get("source_type") == source_type]

    return results[:min(limit, 200)]


def get_current_risk_tier(member_token: str) -> Optional[str]:
    """Return the most recent risk tier for a member."""
    results = _store.get(member_token, [])
    return results[-1].get("risk_tier") if results else None


def get_risk_trend(member_token: str, window: int = 5) -> str:
    """
    Calculate risk trend over the last N results.

    Returns: "increasing" | "decreasing" | "stable"
    """
    results = _store.get(member_token, [])
    if len(results) < 2:
        return "stable"

    recent = results[-window:]
    scores = [r.get("risk_score", 0.0) for r in recent]

    if len(scores) < 2:
        return "stable"

    first_half = sum(scores[:len(scores)//2]) / (len(scores)//2)
    second_half = sum(scores[len(scores)//2:]) / (len(scores) - len(scores)//2)

    delta = second_half - first_half
    if delta > 0.10:
        return "increasing"
    elif delta < -0.10:
        return "decreasing"
    return "stable"


def get_org_summary(org_id: str) -> dict:
    """
    Return aggregate risk distribution for an org.
    Scans all stored results for matching org_id.
    """
    tier_counts = {"low": 0, "moderate": 0, "high": 0, "crisis": 0}
    signal_counts: Dict[str, int] = {}
    members_seen = set()
    pending_reviews = 0

    for member_token, results in _store.items():
        for r in results:
            if r.get("metadata", {}).get("org_id") != org_id:
                continue
            members_seen.add(member_token)
            tier = r.get("risk_tier", "low")
            if tier in tier_counts:
                tier_counts[tier] += 1
            for sig in r.get("active_signals", []):
                code = sig.get("code", "")
                signal_counts[code] = signal_counts.get(code, 0) + 1
            # Count unreviewed high/crisis events
            event_id = r.get("event_id", "")
            if tier in ("high", "crisis") and event_id not in _reviews:
                pending_reviews += 1

    total = sum(tier_counts.values()) or 1
    top_signals = sorted(
        [{"code": k, "frequency": round(v / total, 3)} for k, v in signal_counts.items()],
        key=lambda x: x["frequency"],
        reverse=True,
    )[:10]

    return {
        "org_id": org_id,
        "members_analyzed": len(members_seen),
        "risk_distribution": tier_counts,
        "top_signals": top_signals,
        "pending_reviews": pending_reviews,
    }


def save_review(review: dict) -> None:
    """Record a clinician review action."""
    event_id = review.get("event_id", "unknown")
    _reviews[event_id] = review
    logger.info("Review saved | event_id=%s | action=%s | reviewer=%s",
                event_id, review.get("action"), review.get("reviewer_id"))


def get_review(event_id: str) -> Optional[dict]:
    """Retrieve a review action by event_id."""
    return _reviews.get(event_id)


# ---------------------------------------------------------------------------
# Singleton accessor — used by app.py via get_store()
# ---------------------------------------------------------------------------

class ResultStore:
    """Thin wrapper that delegates to the module-level functions above."""

    def save_result(self, result: dict) -> None:
        save_result(result)

    def get_member_results(
        self,
        member_token: str,
        since: Optional[str] = None,
        source: Optional[str] = None,
        limit: int = 50,
    ) -> List[dict]:
        return get_member_results(member_token, since=since, source_type=source, limit=limit)

    def calculate_risk_trend(self, member_token: str) -> str:
        return get_risk_trend(member_token)

    def get_org_summary(self, org_id: str) -> dict:
        return get_org_summary(org_id)

    def save_review(self, review: dict) -> None:
        save_review(review)

    def get_review(self, event_id: str) -> Optional[dict]:
        return get_review(event_id)


_store_instance = ResultStore()


def get_store() -> ResultStore:
    """Return the singleton ResultStore instance."""
    return _store_instance
