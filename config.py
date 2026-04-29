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
load_dotenv(dotenv_path=_env_path)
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


# AWS credentials
AWS_ACCESS_KEY_ID: str = _require("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY: str = _require("AWS_SECRET_ACCESS_KEY")
AWS_REGION: str = os.getenv("AWS_REGION", "us-east-1")

# Optional session token — required when using temporary credentials (ASIA... keys)
AWS_SESSION_TOKEN: str | None = os.getenv("AWS_SESSION_TOKEN") or None

# Bedrock model
BEDROCK_MODEL_ID: str = os.getenv(
    "BEDROCK_MODEL_ID",
    "us.anthropic.claude-3-5-haiku-20241022-v1:0",
)
print(f"Model is: {BEDROCK_MODEL_ID}")

# Fallback — when False, Bedrock failures raise instead of falling back to regex
ENABLE_FALLBACK: bool = os.getenv("ENABLE_FALLBACK", "true").strip().lower() == "true"

logger.info("Config ready | region=%s | model=%s | enable_fallback=%s | session_token=%s",
            AWS_REGION, BEDROCK_MODEL_ID, ENABLE_FALLBACK,
            "set" if AWS_SESSION_TOKEN else "not set")
