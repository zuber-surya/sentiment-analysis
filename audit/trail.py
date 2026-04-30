"""
audit/trail.py - HIPAA-compliant immutable audit trail.
Writes append-only JSON events to AWS S3 (WORM-compatible).
Falls back to local file logging if S3 is not configured.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import boto3
from botocore.exceptions import ClientError

import config

logger = logging.getLogger(__name__)

# Audit event types per VASL ALAP V1 spec
AUDIT_EVENT_TYPES = {
    "inference_completed",
    "flag_raised",
    "flag_reviewed",
    "consent_rejected",
    "consent_revoked",
    "data_deleted",
    "admin_access",
    "model_promoted",
    "api_key_rotated",
    "auth_failure",
}


def log_event(
    event_type: str,
    event_id: str,
    org_id: str,
    member_token: Optional[str] = None,
    risk_tier: Optional[str] = None,
    action_taken: Optional[str] = None,
    actor_id: str = "system",
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Write an audit event to S3 (or local fallback).
    No raw text is ever included — only structured metadata.

    Args:
        event_type:   One of AUDIT_EVENT_TYPES
        event_id:     The inference/ingestion event ID
        org_id:       Organisation identifier
        member_token: Pseudonymized member token (included only in audit log)
        risk_tier:    Risk tier for inference events
        action_taken: For review events — the clinician action
        actor_id:     System or human actor identifier
        extra:        Additional metadata (no PHI)

    Returns:
        audit_id string
    """
    if event_type not in AUDIT_EVENT_TYPES:
        logger.warning("Unknown audit event type: %s", event_type)

    audit_id = f"aud_{uuid.uuid4().hex[:16]}"
    timestamp = datetime.now(timezone.utc).isoformat()

    entry: Dict[str, Any] = {
        "audit_id": audit_id,
        "timestamp": timestamp,
        "event_type": event_type,
        "actor_id": actor_id,
        "event_id": event_id,
        "org_id": org_id,
    }

    # member_token included ONLY in audit log (not standard logs)
    if member_token:
        entry["member_token"] = member_token
    if risk_tier:
        entry["risk_tier"] = risk_tier
    if action_taken:
        entry["action_taken"] = action_taken
    if extra:
        # Ensure no raw text in extra
        safe_extra = {k: v for k, v in extra.items()
                      if k not in ("text", "response_text", "raw_text")}
        entry.update(safe_extra)

    # SHA-256 integrity checksum
    entry_json = json.dumps(entry, sort_keys=True)
    entry["checksum"] = f"sha256:{hashlib.sha256(entry_json.encode()).hexdigest()}"

    _write_audit_entry(audit_id, timestamp, entry)
    logger.debug("Audit event logged | audit_id=%s | event_type=%s | event_id=%s",
                 audit_id, event_type, event_id)
    return audit_id


def _write_audit_entry(audit_id: str, timestamp: str, entry: dict) -> None:
    """
    Write the audit entry to S3 if configured, otherwise log locally.
    S3 key format: {prefix}{date}/{audit_id}.json
    """
    entry_json = json.dumps(entry, ensure_ascii=False)

    if config.AUDIT_S3_BUCKET:
        _write_to_s3(audit_id, timestamp, entry_json)
    else:
        # Local fallback — log at INFO level (no PHI in entry)
        logger.info("AUDIT | %s", entry_json)


def _write_to_s3(audit_id: str, timestamp: str, entry_json: str) -> None:
    """
    Write a single audit entry to S3 as an individual JSON object.
    Each entry is a separate S3 object for WORM compatibility.
    Key: {prefix}{YYYY-MM-DD}/{audit_id}.json
    """
    date_prefix = timestamp[:10]  # YYYY-MM-DD
    key = f"{config.AUDIT_S3_PREFIX}{date_prefix}/{audit_id}.json"

    try:
        s3 = boto3.client(
            "s3",
            aws_access_key_id=config.AWS_ACCESS_KEY_ID,
            aws_secret_access_key=config.AWS_SECRET_ACCESS_KEY,
            aws_session_token=config.AWS_SESSION_TOKEN,
            region_name=config.AWS_REGION,
        )
        s3.put_object(
            Bucket=config.AUDIT_S3_BUCKET,
            Key=key,
            Body=entry_json.encode("utf-8"),
            ContentType="application/json",
            # Server-side encryption
            ServerSideEncryption="AES256",
        )
        logger.debug("Audit entry written to S3 | bucket=%s | key=%s",
                     config.AUDIT_S3_BUCKET, key)
    except ClientError as exc:
        # Never fail the main pipeline due to audit write failure
        # Log the error and fall back to local logging
        logger.error("S3 audit write failed | key=%s | error=%s", key, exc)
        logger.info("AUDIT_FALLBACK | %s", entry_json)


# ---------------------------------------------------------------------------
# AuditTrail class — used by app.py and super_agent.py
# ---------------------------------------------------------------------------

class AuditTrail:
    """
    Static interface over log_event().
    Accepts keyword arguments and maps them to log_event parameters.
    Unknown kwargs are passed through as `extra`.
    """

    @staticmethod
    def log(
        event_type: str,
        event_id: str = "",
        org_id: str = "unknown",
        member_token: Optional[str] = None,
        risk_tier: Optional[str] = None,
        action_taken: Optional[str] = None,
        actor_id: str = "system",
        **kwargs,
    ) -> str:
        """
        Convenience wrapper around log_event().
        Extra keyword arguments are forwarded as the `extra` dict.
        """
        return log_event(
            event_type=event_type,
            event_id=event_id,
            org_id=org_id,
            member_token=member_token,
            risk_tier=risk_tier,
            action_taken=action_taken,
            actor_id=actor_id,
            extra=kwargs if kwargs else None,
        )
