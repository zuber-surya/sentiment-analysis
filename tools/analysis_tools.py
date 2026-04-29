"""
analysis_tools.py - Rule-based NLP tools used by the agent pipeline.
Decorated with @tool so they can be registered with a Strands Agent.
No external ML dependencies — pure keyword heuristics.
"""

from __future__ import annotations

import logging
import re
from typing import List

from strands import tool

from models.schemas import ActiveSignal

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Signal keyword dictionaries
# ---------------------------------------------------------------------------

SIGNAL_KEYWORDS: dict[str, dict] = {
    "hopelessness": {
        "code": "HOP-03",
        "label": "Hopelessness",
        "confidence": 0.8,
        "patterns": [
            r"\bno point\b",
            r"\bcan'?t continue\b",
            r"\bwhy (even )?try\b",
            r"\bgive up\b",
            r"\bnever get better\b",
            r"\bno hope\b",
            r"\bpointless\b",
            r"\bworthless\b",
            r"\bnothing matters\b",
            r"\bno future\b",
            r"\bidk why i even\b",
        ],
    },
    "isolation": {
        "code": "ISO-07",
        "label": "Isolation",
        "confidence": 0.75,
        "patterns": [
            r"\bnobody\b",
            r"\balone\b",
            r"\bno one (cares|understands|listens)\b",
            r"\bby myself\b",
            r"\bno friends\b",
            r"\bcut off\b",
            r"\bisolated\b",
            r"\bno support\b",
            r"\bfeel invisible\b",
        ],
    },
    "self_harm": {
        "code": "SH-01",
        "label": "Self-Harm / Suicidal Ideation",
        "confidence": 0.95,
        "patterns": [
            r"\bend it\b",
            r"\bunalive\b",
            r"\bhurt myself\b",
            r"\bkill myself\b",
            r"\bsuicid\w*\b",
            r"\bself.?harm\b",
            r"\bcut myself\b",
            r"\bwant to die\b",
            r"\bbetter off (dead|without me)\b",
            r"\bno reason to live\b",
            r"\bend my life\b",
            r"\btake my (own )?life\b",
        ],
    },
}

# Patterns that suggest informal / slang language
SLANG_PATTERNS = [
    r"\bidk\b",
    r"\bngl\b",
    r"\bfr\b",
    r"\blowkey\b",
    r"\bhighkey\b",
    r"\bfeel like\b",
    r"\bkinda\b",
    r"\bsorta\b",
    r"\bgonna\b",
    r"\bwanna\b",
    r"\bgotta\b",
    r"\bbruh\b",
    r"\bfam\b",
    r"\bunalive\b",
]


# ---------------------------------------------------------------------------
# Core detection functions
# ---------------------------------------------------------------------------

@tool
def detect_signals(text: str) -> List[dict]:
    """
    Scan text for clinical risk signals using keyword patterns.
    Returns a list of signal dicts for each matched signal type.
    Each dict contains: code, label, confidence.

    Args:
        text: The member's free-text input to analyze.

    Returns:
        List of signal dicts with keys: code, label, confidence.
    """
    logger.debug("detect_signals called | text_length=%d | preview='%s'",
                 len(text), text[:80].replace("\n", " "))
    normalized = text.lower()
    detected: List[dict] = []

    for signal_key, meta in SIGNAL_KEYWORDS.items():
        for pattern in meta["patterns"]:
            if re.search(pattern, normalized):
                logger.debug("Signal matched | signal=%s | code=%s | pattern='%s'",
                             signal_key, meta["code"], pattern)
                detected.append(
                    {
                        "code": meta["code"],
                        "label": meta["label"],
                        "confidence": meta["confidence"],
                    }
                )
                break  # one match per signal type is enough

    logger.info("detect_signals complete | matched=%d | codes=%s",
                len(detected), [s["code"] for s in detected])
    return detected


@tool
def calculate_risk_tier_and_score(signals: List[dict]) -> dict:
    """
    Apply heuristic rules to map detected signals to a risk tier and score.

    Rules:
      - self_harm signal (SH-01) present → crisis  (score 0.95)
      - 2+ signals                       → high    (score 0.75)
      - 1 signal                         → moderate (score 0.50)
      - 0 signals                        → low     (score 0.10)

    Args:
        signals: List of signal dicts returned by detect_signals.

    Returns:
        Dict with keys: risk_tier (str), risk_score (float).
    """
    logger.debug("calculate_risk_tier_and_score called | signal_count=%d | codes=%s",
                 len(signals), [s["code"] for s in signals])
    codes = {s["code"] for s in signals}

    if "SH-01" in codes:
        result = {"risk_tier": "crisis", "risk_score": 0.95}
    elif len(signals) >= 2:
        result = {"risk_tier": "high", "risk_score": 0.75}
    elif len(signals) == 1:
        result = {"risk_tier": "moderate", "risk_score": 0.50}
    else:
        result = {"risk_tier": "low", "risk_score": 0.10}

    logger.info("Risk tier calculated | tier=%s | score=%.2f | rule='%s'",
                result["risk_tier"], result["risk_score"],
                "self-harm override" if "SH-01" in codes
                else f"{len(signals)} signal(s)")
    return result


@tool
def extract_key_phrases(text: str, signals: List[dict]) -> List[str]:
    """
    Extract the specific phrases from the text that triggered each signal.
    Returns a deduplicated list of matched substrings from the original text.

    Args:
        text: The original member text.
        signals: List of signal dicts returned by detect_signals.

    Returns:
        List of matched phrase strings.
    """
    logger.debug("extract_key_phrases called | text_length=%d | signal_count=%d",
                 len(text), len(signals))
    normalized = text.lower()
    matched_phrases: List[str] = []

    code_to_key = {
        meta["code"]: key for key, meta in SIGNAL_KEYWORDS.items()
    }

    triggered_keys = set()
    for signal in signals:
        key = code_to_key.get(signal["code"])
        if key:
            triggered_keys.add(key)

    logger.debug("Triggered signal keys | keys=%s", triggered_keys)

    for key in triggered_keys:
        meta = SIGNAL_KEYWORDS[key]
        for pattern in meta["patterns"]:
            match = re.search(pattern, normalized)
            if match:
                start, end = match.span()
                phrase = text[start:end].strip()
                matched_phrases.append(phrase)
                logger.debug("Phrase extracted | signal=%s | phrase='%s'", key, phrase)
                break

    if not matched_phrases:
        logger.warning("No key phrases extracted — returning default placeholder.")
        matched_phrases = ["(no specific phrase matched)"]

    logger.info("extract_key_phrases complete | phrases=%s", matched_phrases)
    return matched_phrases


@tool
def detect_cultural_context(text: str) -> List[str]:
    """
    Detect informal or slang language markers in the text.
    Returns a list of context tags such as 'slang', 'informal', or 'standard'.

    Args:
        text: The member's free-text input.

    Returns:
        List of context tag strings.
    """
    logger.debug("detect_cultural_context called | text_length=%d", len(text))
    normalized = text.lower()
    tags: List[str] = []

    slang_hit = any(re.search(p, normalized) for p in SLANG_PATTERNS)
    if slang_hit:
        tags.append("slang")
        logger.debug("Slang pattern matched in text.")

    sentences = [s.strip() for s in text.split(".") if s.strip()]
    avg_len = (
        sum(len(s.split()) for s in sentences) / len(sentences)
        if sentences else 0
    )
    logger.debug("Sentence analysis | sentence_count=%d | avg_word_length=%.1f",
                 len(sentences), avg_len)

    if avg_len < 8 or text == text.lower():
        tags.append("informal")
        logger.debug("Informal marker detected | avg_len=%.1f | all_lowercase=%s",
                     avg_len, text == text.lower())

    if not tags:
        tags = ["standard"]

    logger.info("detect_cultural_context complete | tags=%s", tags)
    return tags
