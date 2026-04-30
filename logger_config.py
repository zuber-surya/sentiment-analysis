"""
logger_config.py - Centralised logging configuration for the risk analysis system.

Log levels:
  DEBUG   - detailed internal state (signal patterns, raw tool outputs,
            guardrail full response, LLM raw response)
  INFO    - normal pipeline activity (agent steps, results)
  WARNING - recoverable issues (Bedrock fallback, missing optional fields)
  ERROR   - failures that affect output (schema errors, consent blocks)

Output:
  Console (stdout) only — compatible with Vercel and other read-only filesystems.
  No file handler — Vercel's /var/task filesystem is read-only.
"""

from __future__ import annotations

import logging
import logging.config
import os
import sys


def setup_logging() -> None:
    """
    Configure logging for the entire application.
    Call once at startup (done automatically on import).

    Log level is controlled by the LOG_LEVEL env var (default: DEBUG).
    Logs go to stdout only — no file I/O, safe on read-only filesystems (Vercel, Lambda, etc.).
    """
    log_level = os.getenv("LOG_LEVEL", "DEBUG").upper()

    config = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": {
                "format": "%(asctime)s | %(levelname)-8s | %(name)-35s | %(message)s",
                "datefmt": "%Y-%m-%d %H:%M:%S",
            },
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "stream": sys.stdout,
                "formatter": "standard",
                "level": log_level,
            },
        },
        "loggers": {
            "agents":     {"level": log_level, "handlers": ["console"], "propagate": False},
            "tools":      {"level": log_level, "handlers": ["console"], "propagate": False},
            "app":        {"level": log_level, "handlers": ["console"], "propagate": False},
            "config":     {"level": log_level, "handlers": ["console"], "propagate": False},
            "audit":      {"level": log_level, "handlers": ["console"], "propagate": False},
            "store":      {"level": log_level, "handlers": ["console"], "propagate": False},
            "monitoring": {"level": log_level, "handlers": ["console"], "propagate": False},
            # Suppress noisy third-party loggers
            "uvicorn.access": {"level": "WARNING", "handlers": ["console"], "propagate": False},
            "botocore":       {"level": "WARNING", "handlers": ["console"], "propagate": False},
            "boto3":          {"level": "WARNING", "handlers": ["console"], "propagate": False},
            "strands":        {"level": "WARNING", "handlers": ["console"], "propagate": False},
            "urllib3":        {"level": "WARNING", "handlers": ["console"], "propagate": False},
        },
        "root": {
            "level": log_level,
            "handlers": ["console"],
        },
    }

    logging.config.dictConfig(config)


setup_logging()
