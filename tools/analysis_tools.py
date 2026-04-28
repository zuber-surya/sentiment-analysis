"""
analysis_tools.py - Rule-based NLP tools used by the agent pipeline.
No external ML dependencies — pure keyword heuristics.
"""

from __future__ import annotations

import re
from typing import List, Tuple

from models.schemas import ActiveSignal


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

def detect_signals(text: str) -> List[ActiveSignal]:
    """
    Scan text for clinical risk signals using keyword patterns.
    Returns a list of ActiveSignal objects for each matched signal type.
    """
    normalized = text.lower()
    detected: List[ActiveSignal] = []

    for signal_key, meta in SIGNAL_KEYWORDS.items():
        for pattern in meta["patterns"]:
            if re.search(pattern, normalized):
                detected.append(
                    ActiveSignal(
                        code=meta["code"],
                        label=meta["label"],
                        confidence=meta["confidence"],
                    )
                )
                break  # one match per signal type is enough

    return detected


def calculate_risk_tier_and_score(
    signals: List[ActiveSignal],
) -> Tuple[str, float]:
    """
    Apply heuristic rules to map detected signals to a risk tier and score.

    Rules:
      - self_harm signal present  → crisis  (score 0.95)
      - 2+ signals                → high    (score 0.75)
      - 1 signal                  → moderate (score 0.50)
      - 0 signals                 → low     (score 0.10)
    """
    codes = {s.code for s in signals}

    if "SH-01" in codes:
        return "crisis", 0.95

    count = len(signals)
    if count >= 2:
        return "high", 0.75
    if count == 1:
        return "moderate", 0.50

    return "low", 0.10


def extract_key_phrases(text: str, signals: List[ActiveSignal]) -> List[str]:
    """
    Extract the specific phrases from the text that triggered each signal.
    Returns a deduplicated list of matched substrings.
    """
    normalized = text.lower()
    matched_phrases: List[str] = []

    # Build a reverse map: code → signal_key
    code_to_key = {
        meta["code"]: key for key, meta in SIGNAL_KEYWORDS.items()
    }

    triggered_keys = set()
    for signal in signals:
        key = code_to_key.get(signal.code)
        if key:
            triggered_keys.add(key)

    for key in triggered_keys:
        meta = SIGNAL_KEYWORDS[key]
        for pattern in meta["patterns"]:
            match = re.search(pattern, normalized)
            if match:
                # Return the original-case substring from the source text
                start, end = match.span()
                matched_phrases.append(text[start:end].strip())
                break

    return matched_phrases if matched_phrases else ["(no specific phrase matched)"]


def detect_cultural_context(text: str) -> List[str]:
    """
    Detect informal or slang language markers in the text.
    Returns a list of context tags e.g. ['slang', 'informal'].
    """
    normalized = text.lower()
    tags: List[str] = []

    slang_hit = any(
        re.search(p, normalized) for p in SLANG_PATTERNS
    )
    if slang_hit:
        tags.append("slang")

    # Informal: short sentences, missing punctuation, lowercase-heavy
    sentences = [s.strip() for s in text.split(".") if s.strip()]
    avg_len = (
        sum(len(s.split()) for s in sentences) / len(sentences)
        if sentences
        else 0
    )
    if avg_len < 8 or text == text.lower():
        tags.append("informal")

    return tags if tags else ["standard"]
