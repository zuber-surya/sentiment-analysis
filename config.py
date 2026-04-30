"""
config.py - Loads environment variables from .env and exposes typed config.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from logger_config import setup_logging

# Initialise logging before anything else
setup_logging()

logger = logging.getLogger(__name__)

# Load .env from project root
_env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=_env_path, override=True)
logger.debug("Loaded .env from %s", _env_path)


def _require(key: str) -> str:
    value = os.getenv(key)
    if not value:
        logger.error("Required environment variable '%s' is not set.", key)
        raise EnvironmentError(
            f"Required environment variable '{key}' is not set. "
            f"Copy .env.example to .env and fill in your values."
        )
    logger.debug("Config loaded | key=%s | value=***", key)
    return value


# ── AWS credentials ────────────────────────────────────────────────────────
AWS_ACCESS_KEY_ID: str | None = os.getenv("AWS_ACCESS_KEY_ID") or None
AWS_SECRET_ACCESS_KEY: str | None = os.getenv("AWS_SECRET_ACCESS_KEY") or None
AWS_REGION: str = os.getenv("AWS_REGION", "us-east-1")
AWS_SESSION_TOKEN: str | None = os.getenv("AWS_SESSION_TOKEN") or None

# ── Bedrock model ──────────────────────────────────────────────────────────
BEDROCK_MODEL_ID: str = os.getenv(
    "BEDROCK_MODEL_ID",
    "us.anthropic.claude-3-5-haiku-20241022-v1:0",
)

# ── Bedrock Guardrails (optional) ──────────────────────────────────────────
BEDROCK_GUARDRAIL_ID: str | None = os.getenv("BEDROCK_GUARDRAIL_ID") or None
BEDROCK_GUARDRAIL_VERSION: str = os.getenv("BEDROCK_GUARDRAIL_VERSION", "1")

# ── Fallback ───────────────────────────────────────────────────────────────
ENABLE_FALLBACK: bool = os.getenv("ENABLE_FALLBACK", "true").strip().lower() == "true"

# ── Audit trail (S3) ───────────────────────────────────────────────────────
AUDIT_S3_BUCKET: str | None = os.getenv("AUDIT_S3_BUCKET") or None
AUDIT_S3_PREFIX: str = os.getenv("AUDIT_S3_PREFIX", "audit-trail/")

# ── JWT Auth ───────────────────────────────────────────────────────────────
JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "change-me-in-production-use-strong-secret")
JWT_ALGORITHM: str = os.getenv("JWT_ALGORITHM", "HS256")
JWT_EXPIRY_MINUTES: int = int(os.getenv("JWT_EXPIRY_MINUTES", "60"))

logger.info(
    "Config ready | region=%s | model=%s | enable_fallback=%s | "
    "guardrail=%s | audit_s3=%s | session_token=%s",
    AWS_REGION, BEDROCK_MODEL_ID, ENABLE_FALLBACK,
    BEDROCK_GUARDRAIL_ID or "none",
    AUDIT_S3_BUCKET or "none",
    "set" if AWS_SESSION_TOKEN else "not set",
)
