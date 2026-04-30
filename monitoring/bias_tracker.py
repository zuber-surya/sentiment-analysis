"""
monitoring/bias_tracker.py - Bias monitoring for false positive/negative rates
by demographic subgroup. In-memory counters, Prometheus-compatible metrics.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# Alert thresholds per VASL ALAP V1 spec
FPR_ALERT_THRESHOLD = 0.15   # False positive rate
FNR_ALERT_THRESHOLD = 0.20   # False negative rate (high-risk tier)

# Subgroup counters: subgroup -> {tp, fp, tn, fn}
_counters: Dict[str, Dict[str, int]] = defaultdict(
    lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "total": 0}
)

# Overall counters
_overall: Dict[str, int] = {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "total": 0}


def record_inference(
    risk_tier: str,
    demographic_subgroup: Optional[str] = None,
) -> None:
    """
    Record an inference event for bias tracking.
    Called after each inference completes.

    Args:
        risk_tier:            The predicted risk tier
        demographic_subgroup: Optional subgroup identifier (e.g. "race:black", "gender:trans")
    """
    _overall["total"] += 1
    if demographic_subgroup:
        _counters[demographic_subgroup]["total"] += 1
    logger.debug("Bias tracker: inference recorded | tier=%s | subgroup=%s",
                 risk_tier, demographic_subgroup or "none")


def record_review_action(
    event_id: str,
    action: str,
    predicted_tier: str,
    demographic_subgroup: Optional[str] = None,
) -> None:
    """
    Record a clinician review action for bias tracking.
    Called when a clinician submits a review via POST /v1/review/action.

    Args:
        event_id:             The inference event ID
        action:               The clinician action (e.g. "flagged_false_positive")
        predicted_tier:       The AI-predicted risk tier
        demographic_subgroup: Optional subgroup identifier
    """
    is_high_risk = predicted_tier in ("high", "crisis")

    if action == "flagged_false_positive":
        # AI said high/crisis but clinician says it wasn't
        _overall["fp"] += 1
        if demographic_subgroup:
            _counters[demographic_subgroup]["fp"] += 1
        logger.info("False positive recorded | event_id=%s | subgroup=%s",
                    event_id, demographic_subgroup or "none")
        _check_fpr_alert(demographic_subgroup)

    elif action in ("contacted_member", "scheduled_session", "escalated_to_crisis"):
        # Clinician confirmed the flag was valid
        if is_high_risk:
            _overall["tp"] += 1
            if demographic_subgroup:
                _counters[demographic_subgroup]["tp"] += 1

    elif action == "no_action_required" and is_high_risk:
        # High-risk flag but no action needed — borderline FP
        _overall["fp"] += 1
        if demographic_subgroup:
            _counters[demographic_subgroup]["fp"] += 1


def get_bias_report() -> dict:
    """
    Return FPR/FNR by subgroup and overall.
    Flags any subgroup exceeding alert thresholds.
    """
    report = {
        "overall": _compute_rates(_overall),
        "subgroups": {},
        "alerts": [],
    }

    for subgroup, counts in _counters.items():
        rates = _compute_rates(counts)
        report["subgroups"][subgroup] = rates

        if rates["fpr"] is not None and rates["fpr"] > FPR_ALERT_THRESHOLD:
            report["alerts"].append({
                "type": "FPR_EXCEEDED",
                "subgroup": subgroup,
                "fpr": rates["fpr"],
                "threshold": FPR_ALERT_THRESHOLD,
            })
        if rates["fnr"] is not None and rates["fnr"] > FNR_ALERT_THRESHOLD:
            report["alerts"].append({
                "type": "FNR_EXCEEDED",
                "subgroup": subgroup,
                "fnr": rates["fnr"],
                "threshold": FNR_ALERT_THRESHOLD,
            })

    return report


def get_prometheus_metrics() -> str:
    """
    Return bias metrics in Prometheus text format.
    Exposed at GET /metrics.
    """
    lines = [
        "# HELP alap_bias_fpr False positive rate by subgroup",
        "# TYPE alap_bias_fpr gauge",
        "# HELP alap_bias_fnr False negative rate by subgroup",
        "# TYPE alap_bias_fnr gauge",
        "# HELP alap_inference_total Total inferences",
        "# TYPE alap_inference_total counter",
    ]

    overall_rates = _compute_rates(_overall)
    lines.append(f'alap_inference_total {_overall["total"]}')
    if overall_rates["fpr"] is not None:
        lines.append(f'alap_bias_fpr{{subgroup="overall"}} {overall_rates["fpr"]:.4f}')
    if overall_rates["fnr"] is not None:
        lines.append(f'alap_bias_fnr{{subgroup="overall"}} {overall_rates["fnr"]:.4f}')

    for subgroup, counts in _counters.items():
        rates = _compute_rates(counts)
        safe_sg = subgroup.replace('"', "'").replace("\\", "/")
        if rates["fpr"] is not None:
            lines.append(f'alap_bias_fpr{{subgroup="{safe_sg}"}} {rates["fpr"]:.4f}')
        if rates["fnr"] is not None:
            lines.append(f'alap_bias_fnr{{subgroup="{safe_sg}"}} {rates["fnr"]:.4f}')

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _compute_rates(counts: dict) -> dict:
    tp = counts.get("tp", 0)
    fp = counts.get("fp", 0)
    tn = counts.get("tn", 0)
    fn = counts.get("fn", 0)

    fpr = fp / (fp + tn) if (fp + tn) > 0 else None
    fnr = fn / (fn + tp) if (fn + tp) > 0 else None
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None

    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "total": counts.get("total", 0),
        "fpr": round(fpr, 4) if fpr is not None else None,
        "fnr": round(fnr, 4) if fnr is not None else None,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
    }


def _check_fpr_alert(subgroup: Optional[str]) -> None:
    if not subgroup:
        return
    rates = _compute_rates(_counters[subgroup])
    if rates["fpr"] is not None and rates["fpr"] > FPR_ALERT_THRESHOLD:
        logger.warning(
            "BIAS ALERT: FPR exceeded threshold | subgroup=%s | fpr=%.3f | threshold=%.2f",
            subgroup, rates["fpr"], FPR_ALERT_THRESHOLD,
        )


# ---------------------------------------------------------------------------
# Singleton accessor — used by app.py and super_agent.py via get_tracker()
# ---------------------------------------------------------------------------

class BiasTracker:
    """Thin wrapper that delegates to the module-level functions above."""

    def record_inference(
        self,
        risk_tier: str,
        demographic: Optional[str] = None,
    ) -> None:
        record_inference(risk_tier=risk_tier, demographic_subgroup=demographic)

    def record_false_positive(self, demographic: Optional[str] = None) -> None:
        """Convenience method called when a clinician flags a false positive."""
        record_review_action(
            event_id="unknown",
            action="flagged_false_positive",
            predicted_tier="high",
            demographic_subgroup=demographic,
        )

    def get_report(self) -> dict:
        return get_bias_report()

    def get_prometheus_metrics(self) -> str:
        return get_prometheus_metrics()


_tracker_instance = BiasTracker()


def get_tracker() -> BiasTracker:
    """Return the singleton BiasTracker instance."""
    return _tracker_instance
