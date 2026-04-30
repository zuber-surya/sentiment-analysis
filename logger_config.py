"""
logger_config.py - Centralised logging configuration for the risk analysis system.

Log levels:
  DEBUG   - detailed internal state (signal patterns, raw tool outputs,
            guardrail full response, LLM raw response)
  INFO    - normal pipeline activity (agent steps, results)
  WARNING - recoverable issues (Bedrock fallback, missing optional fields)
  ERROR   - failures that affect output (schema errors, consent blocks)

Output:
  Console — all logs at LOG_LEVEL (default: DEBUG)
  File    — logs/app.log — all DEBUG+ logs, rotated at 10 MB, keeps 5 backups
"""

from __future__ import annotations

import logging
import logging.config
import logging.handlers
import os
import sys
from pathlib import Path


def setup_logging() -> None:
    """
    Configure logging for the entire application.
    Call once at startup (done automatically on import).

    Log level is controlled by the LOG_LEVEL env var (default: DEBUG).
    Format: timestamp | level | module | message

    Logs are written to:
      - stdout (console) — for live terminal viewing
      - logs/app.log     — rotating file, useful for reviewing guardrail
                           and LLM responses after a request completes
    """
    log_level = os.getenv("LOG_LEVEL", "DEBUG").upper()

    # Ensure logs/ directory exists
    log_dir = Path(__file__).parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = str(log_dir / "app.log")

    config = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": {
                "format": "%(asctime)s | %(levelname)-8s | %(name)-35s | %(message)s",
                "datefmt": "%Y-%m-%d %H:%M:%S",
            },
            "brief": {
                "format": "%(levelname)-8s | %(name)s | %(message)s",
            },
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "stream": sys.stdout,
                "formatter": "standard",
                "level": log_level,
            },
            "file": {
                "class": "logging.handlers.RotatingFileHandler",
                "filename": log_file,
                "maxBytes": 10 * 1024 * 1024,   # 10 MB per file
                "backupCount": 5,                 # keep app.log + 5 rotated backups
                "encoding": "utf-8",
                "formatter": "standard",
                "level": "DEBUG",                 # always capture DEBUG to file
            },
        },
        "loggers": {
            # Application loggers — console + file
            "agents": {"level": log_level, "handlers": ["console", "file"], "propagate": False},
            "tools":  {"level": log_level, "handlers": ["console", "file"], "propagate": False},
            "app":    {"level": log_level, "handlers": ["console", "file"], "propagate": False},
            "config": {"level": log_level, "handlers": ["console", "file"], "propagate": False},
            "audit":  {"level": log_level, "handlers": ["console", "file"], "propagate": False},
            "store":  {"level": log_level, "handlers": ["console", "file"], "propagate": False},
            "monitoring": {"level": log_level, "handlers": ["console", "file"], "propagate": False},
            # Suppress noisy third-party loggers (console only — still write to file at WARNING+)
            "uvicorn.access": {"level": "WARNING", "handlers": ["console", "file"], "propagate": False},
            "botocore":       {"level": "WARNING", "handlers": ["file"],            "propagate": False},
            "boto3":          {"level": "WARNING", "handlers": ["file"],            "propagate": False},
            "strands":        {"level": "WARNING", "handlers": ["file"],            "propagate": False},
            "urllib3":        {"level": "WARNING", "handlers": ["file"],            "propagate": False},
        },
        "root": {
            "level": log_level,
            "handlers": ["console", "file"],
        },
    }

    logging.config.dictConfig(config)


# Apply on import so any module that does `from logger_config import setup_logging`
# and calls it gets a consistent setup.
setup_logging()
