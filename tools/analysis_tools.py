"""
analysis_tools.py - Rule-based NLP tools used by the agent pipeline.
Decorated with @tool so they can be registered with a Strands Agent.
Full 42-signal taxonomy from VASL ALAP V1 spec.
"""

from __future__ import annotations

import logging
import re
from typing import List

from strands import tool

from models.schemas import ActiveSignal

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Full 42-signal taxonomy — VASL ALAP V1 Spec
# Dimensions: Hopelessness (HOP), Isolation (ISO), Self-Harm (SHA),
#             Crisis Escalation (CRS), Cultural Context Modifiers (CCM)
# ---------------------------------------------------------------------------

SIGNAL_KEYWORDS: dict[str, dict] = {

    # ── DIMENSION 1: Hopelessness & Despair (HOP-01 to HOP-08) ──────────
    "HOP-01": {
        "code": "HOP-01", "label": "Direct hopelessness", "confidence": 0.85,
        "patterns": [
            r"\bthere is no point\b", r"\bno point in anything\b",
            r"\bnothing matters\b", r"\bwhat's the point\b",
            r"\bwhat is the point\b", r"\bno reason to go on\b",
        ],
    },
    "HOP-02": {
        "code": "HOP-02", "label": "Futility expression", "confidence": 0.78,
        "patterns": [
            r"\bwill never get better\b", r"\bnever going to change\b",
            r"\bno future\b", r"\bno hope\b", r"\bhopeless\b",
            r"\bpointless\b", r"\bworthless\b",
        ],
    },
    "HOP-03": {
        "code": "HOP-03", "label": "Indirect hopelessness", "confidence": 0.80,
        "patterns": [
            r"\bcan'?t keep (doing|going)\b", r"\bcan'?t continue\b",
            r"\bwhy (even )?try\b", r"\bidk why i even\b",
            r"\bno point\b", r"\bgive up\b", r"\bgiven up\b",
            r"\btired of trying\b", r"\bcan'?t do this (no more|anymore)\b",
        ],
    },
    "HOP-04": {
        "code": "HOP-04", "label": "Worthlessness", "confidence": 0.82,
        "patterns": [
            r"\bi am worthless\b", r"\bi'?m worthless\b",
            r"\bnobody (would )?care(s)? (if i|about me)\b",
            r"\bno one would notice\b", r"\bwouldn'?t be missed\b",
            r"\bbetter off without me\b",
        ],
    },
    "HOP-05": {
        "code": "HOP-05", "label": "Trapped feeling", "confidence": 0.77,
        "patterns": [
            r"\bno way out\b", r"\btrapped\b", r"\bstuck forever\b",
            r"\bcan'?t escape\b", r"\bno escape\b", r"\bno exit\b",
        ],
    },
    "HOP-06": {
        "code": "HOP-06", "label": "Burden to others", "confidence": 0.83,
        "patterns": [
            r"\bi'?m a burden\b", r"\beveryone would be better\b",
            r"\bbetter off without me\b", r"\bjust a burden\b",
            r"\bonly make things worse\b",
        ],
    },
    "HOP-07": {
        "code": "HOP-07", "label": "Performative positivity mask", "confidence": 0.72,
        "patterns": [
            r"\beverything is fine now\b", r"\bi'?m over it\b",
            r"\ball good now\b", r"\bdon'?t worry about me\b",
            r"\bi'?m okay now\b", r"\bforgot about it\b",
        ],
    },
    "HOP-08": {
        "code": "HOP-08", "label": "Loss of meaning", "confidence": 0.76,
        "patterns": [
            r"\bno meaning\b", r"\blife has no meaning\b",
            r"\bwhat'?s the use\b", r"\bwhy bother\b",
            r"\bnothing to live for\b",
        ],
    },

    # ── DIMENSION 2: Isolation & Withdrawal (ISO-01 to ISO-09) ──────────
    "ISO-01": {
        "code": "ISO-01", "label": "Social withdrawal", "confidence": 0.74,
        "patterns": [
            r"\bpulling away\b", r"\bwithdrawing\b", r"\bpushing everyone away\b",
            r"\bdon'?t want to see anyone\b", r"\bavoiding everyone\b",
        ],
    },
    "ISO-02": {
        "code": "ISO-02", "label": "Disconnection from community", "confidence": 0.73,
        "patterns": [
            r"\bdon'?t belong\b", r"\bdon'?t fit in\b",
            r"\boutcast\b", r"\bno community\b", r"\bno one gets me\b",
            r"\bnobody understands\b",
        ],
    },
    "ISO-03": {
        "code": "ISO-03", "label": "Physical isolation", "confidence": 0.71,
        "patterns": [
            r"\balone in my room\b", r"\bstaying in\b", r"\bnot leaving\b",
            r"\bby myself\b", r"\bno one around\b", r"\bcompletely alone\b",
        ],
    },
    "ISO-04": {
        "code": "ISO-04", "label": "Unseen / unchecked", "confidence": 0.81,
        "patterns": [
            r"\bnobody (ever )?checks (on me|in)\b",
            r"\bno one checks\b", r"\binvisible\b",
            r"\bfeel invisible\b", r"\bunnoticed\b",
            r"\bnobody notices\b", r"\bnobody\b",
        ],
    },
    "ISO-05": {
        "code": "ISO-05", "label": "Emotional isolation", "confidence": 0.75,
        "patterns": [
            r"\bno one (cares|understands|listens)\b",
            r"\bnobody cares\b", r"\bno support\b",
            r"\bno one to talk to\b", r"\bno friends\b",
        ],
    },
    "ISO-06": {
        "code": "ISO-06", "label": "Loneliness", "confidence": 0.73,
        "patterns": [
            r"\bso lonely\b", r"\bfeel so alone\b",
            r"\bcompletely alone\b", r"\balone\b",
            r"\blonely\b", r"\bisolated\b",
        ],
    },
    "ISO-07": {
        "code": "ISO-07", "label": "Isolation — general", "confidence": 0.75,
        "patterns": [
            r"\bcut off\b", r"\bno one\b", r"\bno support\b",
        ],
    },
    "ISO-08": {
        "code": "ISO-08", "label": "Community / family rejection", "confidence": 0.85,
        "patterns": [
            r"\bfamily doesn'?t (get|understand|accept)\b",
            r"\bkicked out\b", r"\brejected by\b",
            r"\bmy family (hates|disowned)\b",
            r"\bparents don'?t accept\b", r"\bdisowned\b",
        ],
    },
    "ISO-09": {
        "code": "ISO-09", "label": "Digital / online isolation", "confidence": 0.68,
        "patterns": [
            r"\bno one replies\b", r"\bleft on read\b",
            r"\bno one texts\b", r"\bno one reaches out\b",
        ],
    },

    # ── DIMENSION 3: Self-Harm Ideation (SHA-01 to SHA-07) ──────────────
    "SHA-01": {
        "code": "SHA-01", "label": "Direct self-harm statement", "confidence": 0.95,
        "patterns": [
            r"\bhurt myself\b", r"\bcut myself\b",
            r"\bself.?harm\b", r"\bself.?injur\w*\b",
        ],
    },
    "SHA-02": {
        "code": "SHA-02", "label": "Suicidal ideation — direct", "confidence": 0.97,
        "patterns": [
            r"\bkill myself\b", r"\bsuicid\w*\b",
            r"\bwant to die\b", r"\bend my life\b",
            r"\btake my (own )?life\b", r"\bno reason to live\b",
        ],
    },
    "SHA-03": {
        "code": "SHA-03", "label": "Coded self-harm ideation", "confidence": 0.92,
        "patterns": [
            r"\bunalive\b", r"\bend it\b", r"\bend it all\b",
            r"\bmaking it stop\b", r"\bmake it stop\b",
            r"\bending it\b",
        ],
    },
    "SHA-04": {
        "code": "SHA-04", "label": "Passive death wish", "confidence": 0.88,
        "patterns": [
            r"\bwish i was dead\b", r"\bwish i weren'?t here\b",
            r"\bwish i could disappear\b", r"\bwant to disappear\b",
            r"\bbetter off dead\b",
        ],
    },
    "SHA-05": {
        "code": "SHA-05", "label": "Prior self-harm disclosure", "confidence": 0.85,
        "patterns": [
            r"\bused to (cut|hurt)\b", r"\bi (have|had) cut\b",
            r"\bstarted (cutting|hurting)\b",
            r"\brelapsed\b",
        ],
    },
    "SHA-06": {
        "code": "SHA-06", "label": "Indirect method reference", "confidence": 0.80,
        "patterns": [
            r"\bpills in the (cabinet|bathroom|house)\b",
            r"\bknife\b", r"\bblades\b",
            r"\bthinking about (ways|how)\b",
        ],
    },
    "SHA-07": {
        "code": "SHA-07", "label": "Self-harm as coping", "confidence": 0.82,
        "patterns": [
            r"\bonly thing that helps\b", r"\bonly way to feel\b",
            r"\bonly way to cope\b", r"\bonly relief\b",
        ],
    },

    # ── DIMENSION 4: Crisis Escalation Markers (CRS-01 to CRS-06) ───────
    "CRS-01": {
        "code": "CRS-01", "label": "Acute escalation language", "confidence": 0.88,
        "patterns": [
            r"\bcan'?t take (it|this) anymore\b",
            r"\bat my (breaking|limit)\b",
            r"\bcan'?t handle (this|it) anymore\b",
            r"\babout to break\b",
        ],
    },
    "CRS-02": {
        "code": "CRS-02", "label": "Time-bounding", "confidence": 0.90,
        "patterns": [
            r"\bjust (gotta|need to) make it (through|to) tonight\b",
            r"\bafter (tonight|tomorrow|this week)\b",
            r"\bone more (day|night|week)\b",
            r"\blast (night|day|time)\b",
        ],
    },
    "CRS-03": {
        "code": "CRS-03", "label": "Giving away possessions", "confidence": 0.87,
        "patterns": [
            r"\bgiving away\b", r"\bgave away my\b",
            r"\bdon'?t need (my|these|this) anymore\b",
            r"\bkeep my (stuff|things|belongings)\b",
        ],
    },
    "CRS-04": {
        "code": "CRS-04", "label": "Sudden calm after distress", "confidence": 0.75,
        "patterns": [
            r"\bfinally (at )?peace\b", r"\bfeel calm now\b",
            r"\bfigured it out\b", r"\bknow what to do now\b",
            r"\bdon'?t have to worry anymore\b",
        ],
    },
    "CRS-05": {
        "code": "CRS-05", "label": "Farewell pattern", "confidence": 0.93,
        "patterns": [
            r"\btell (everyone|them|him|her|my family) i love (them|you)\b",
            r"\bgoodbye\b", r"\bfarewell\b",
            r"\bthank you for everything\b",
            r"\bsorry for everything\b",
            r"\btake care of (yourself|everyone)\b",
        ],
    },
    "CRS-06": {
        "code": "CRS-06", "label": "Plan or method mention", "confidence": 0.94,
        "patterns": [
            r"\bi have a plan\b", r"\bknow how (i'?ll|to)\b",
            r"\bwhen i do it\b", r"\bwhen it'?s done\b",
        ],
    },

    # ── DIMENSION 5: Cultural Context Modifiers (CCM-01 to CCM-12) ──────
    "CCM-01": {
        "code": "CCM-01", "label": "AAVE register", "confidence": 0.65,
        "patterns": [
            r"\bidk\b", r"\bngl\b", r"\bfr\b", r"\bfr fr\b",
            r"\blow ?key\b", r"\bhigh ?key\b", r"\bno cap\b",
            r"\bfacts\b", r"\bslay\b", r"\bperiodt\b",
        ],
    },
    "CCM-02": {
        "code": "CCM-02", "label": "Youth slang register", "confidence": 0.60,
        "patterns": [
            r"\bkinda\b", r"\bsorta\b", r"\bgonna\b",
            r"\bwanna\b", r"\bgotta\b", r"\bbruh\b",
            r"\bfam\b", r"\blit\b", r"\bvibing\b",
        ],
    },
    "CCM-03": {
        "code": "CCM-03", "label": "Code-switching marker", "confidence": 0.68,
        "patterns": [
            r"\bngl low ?key\b", r"\bidk fr\b",
            r"\bbeen struggling fr\b", r"\blow ?key been\b",
        ],
    },
    "CCM-04": {
        "code": "CCM-04", "label": "Minimization", "confidence": 0.70,
        "patterns": [
            r"\bit'?s not that deep\b", r"\bnot a big deal\b",
            r"\bdon'?t worry about it\b", r"\bi'?m fine\b",
            r"\bjust tired\b", r"\bwhatever\b",
        ],
    },
    "CCM-05": {
        "code": "CCM-05", "label": "Informal register", "confidence": 0.55,
        "patterns": [
            r"\bfeeling some type of way\b", r"\bon god\b",
            r"\bdeadasss\b", r"\bdeadass\b",
        ],
    },
    "CCM-06": {
        "code": "CCM-06", "label": "Indirect disclosure pattern", "confidence": 0.67,
        "patterns": [
            r"\bnot gonna lie\b", r"\bif i'?m being honest\b",
            r"\bcan i be real\b", r"\breal talk\b",
            r"\bbetween us\b",
        ],
    },
    "CCM-07": {
        "code": "CCM-07", "label": "Spiritual / religious distress", "confidence": 0.72,
        "patterns": [
            r"\bgod (doesn'?t|don'?t) care\b", r"\bpraying but nothing\b",
            r"\bwhy would god\b", r"\bfaith is gone\b",
        ],
    },
    "CCM-08": {
        "code": "CCM-08", "label": "Racial / identity stressor", "confidence": 0.74,
        "patterns": [
            r"\bbeing (black|brown|asian|latino|indigenous)\b",
            r"\bmy skin\b", r"\brace\b", r"\bracism\b",
            r"\bdiscrimination\b",
        ],
    },
    "CCM-09": {
        "code": "CCM-09", "label": "LGBTQ+ identity stressor", "confidence": 0.78,
        "patterns": [
            r"\bcoming out\b", r"\bmy sexuality\b",
            r"\bbeing (gay|trans|queer|bi|nonbinary)\b",
            r"\bgender identity\b", r"\bpronoun\b",
        ],
    },
    "CCM-10": {
        "code": "CCM-10", "label": "Anti-LGBTQ+ environmental stressor", "confidence": 0.80,
        "patterns": [
            r"\bmy state (just )?passed\b", r"\bnew (law|bill|ban)\b",
            r"\banti.?(trans|gay|lgbtq)\b",
            r"\bthey'?re banning\b",
        ],
    },
    "CCM-11": {
        "code": "CCM-11", "label": "First-gen / immigrant stressor", "confidence": 0.70,
        "patterns": [
            r"\bfirst (gen|generation)\b", r"\bimmigrant\b",
            r"\bmy parents don'?t understand (american|this)\b",
            r"\bcultural pressure\b",
        ],
    },
    "CCM-12": {
        "code": "CCM-12", "label": "Academic / achievement pressure", "confidence": 0.65,
        "patterns": [
            r"\bfailing (school|class|out)\b", r"\bdropping out\b",
            r"\bcan'?t keep up\b", r"\bdisappointing (my parents|everyone)\b",
            r"\bschool is too much\b",
        ],
    },
}

# Slang patterns for cultural context detection
SLANG_PATTERNS = [
    r"\bidk\b", r"\bngl\b", r"\bfr\b", r"\blow ?key\b", r"\bhigh ?key\b",
    r"\bfeel like\b", r"\bkinda\b", r"\bsorta\b", r"\bgonna\b",
    r"\bwanna\b", r"\bgotta\b", r"\bbruh\b", r"\bfam\b", r"\bunalive\b",
    r"\bno cap\b", r"\bdeadass\b", r"\bon god\b",
]

# Priority override: these signal codes always escalate to crisis regardless of count
CRISIS_OVERRIDE_CODES = {"SHA-01", "SHA-02", "SHA-03", "SHA-04", "CRS-05", "CRS-06"}

# High-risk escalation codes (2+ signals → high, but these alone → high)
HIGH_RISK_CODES = {"SHA-05", "SHA-06", "SHA-07", "CRS-01", "CRS-02", "CRS-03", "CRS-04"}


# ---------------------------------------------------------------------------
# Core detection functions
# ---------------------------------------------------------------------------

@tool
def detect_signals(text: str) -> List[dict]:
    """
    Scan text for clinical risk signals using the full 42-signal taxonomy.
    Returns a list of signal dicts for each matched signal type.
    Each dict contains: code, label, confidence, dimension.

    Args:
        text: The member's free-text input to analyze.

    Returns:
        List of signal dicts with keys: code, label, confidence, dimension.
    """
    logger.debug("detect_signals called | text_length=%d | preview='%s'",
                 len(text), text[:80].replace("\n", " "))
    normalized = text.lower()
    detected: List[dict] = []

    for code, meta in SIGNAL_KEYWORDS.items():
        for pattern in meta["patterns"]:
            if re.search(pattern, normalized):
                dimension = _get_dimension(code)
                logger.debug("Signal matched | code=%s | label=%s | pattern='%s'",
                             code, meta["label"], pattern)
                detected.append({
                    "code": meta["code"],
                    "label": meta["label"],
                    "confidence": meta["confidence"],
                    "dimension": dimension,
                })
                break  # one match per signal code

    logger.info("detect_signals complete | matched=%d | codes=%s",
                len(detected), [s["code"] for s in detected])
    return detected


@tool
def calculate_risk_tier_and_score(signals: List[dict]) -> dict:
    """
    Apply heuristic rules to map detected signals to a risk tier and score.

    Rules (priority order):
      - Any crisis-override signal (SHA-01/02/03/04, CRS-05/06) → crisis (0.95)
      - Any high-risk signal alone (SHA-05–07, CRS-01–04)       → high   (0.80)
      - 3+ signals of any type                                   → high   (0.75)
      - 2 signals                                                → high   (0.70)
      - 1 signal                                                 → moderate (0.50)
      - 0 signals                                                → low   (0.10)

    Args:
        signals: List of signal dicts returned by detect_signals.

    Returns:
        Dict with keys: risk_tier (str), risk_score (float).
    """
    logger.debug("calculate_risk_tier_and_score | signal_count=%d | codes=%s",
                 len(signals), [s["code"] for s in signals])
    codes = {s["code"] for s in signals}

    if codes & CRISIS_OVERRIDE_CODES:
        result = {"risk_tier": "crisis", "risk_score": 0.95}
    elif codes & HIGH_RISK_CODES:
        result = {"risk_tier": "high", "risk_score": 0.80}
    elif len(signals) >= 3:
        result = {"risk_tier": "high", "risk_score": 0.75}
    elif len(signals) == 2:
        result = {"risk_tier": "high", "risk_score": 0.70}
    elif len(signals) == 1:
        result = {"risk_tier": "moderate", "risk_score": 0.50}
    else:
        result = {"risk_tier": "low", "risk_score": 0.10}

    logger.info("Risk tier | tier=%s | score=%.2f | trigger_codes=%s",
                result["risk_tier"], result["risk_score"],
                list(codes & (CRISIS_OVERRIDE_CODES | HIGH_RISK_CODES)) or f"{len(signals)} signals")
    return result


@tool
def extract_key_phrases(text: str, signals: List[dict]) -> List[dict]:
    """
    Extract the specific phrases from the text that triggered each signal.
    Returns SHAP-style attribution dicts with span, weight, and signal code.

    Args:
        text: The original member text.
        signals: List of signal dicts returned by detect_signals.

    Returns:
        List of attribution dicts: {span, weight, signal, label}
    """
    logger.debug("extract_key_phrases | text_length=%d | signal_count=%d",
                 len(text), len(signals))
    normalized = text.lower()
    attributions: List[dict] = []

    for signal in signals:
        code = signal["code"]
        meta = SIGNAL_KEYWORDS.get(code)
        if not meta:
            continue
        for pattern in meta["patterns"]:
            match = re.search(pattern, normalized)
            if match:
                start, end = match.span()
                span = text[start:end].strip()
                attributions.append({
                    "span": span,
                    "weight": round(signal["confidence"], 2),
                    "signal": code,
                    "label": meta["label"],
                })
                logger.debug("Attribution | code=%s | span='%s' | weight=%.2f",
                             code, span, signal["confidence"])
                break

    if not attributions:
        logger.warning("No key phrases extracted.")

    logger.info("extract_key_phrases complete | attributions=%d", len(attributions))
    return attributions


@tool
def detect_cultural_context(text: str) -> List[str]:
    """
    Detect informal, slang, or culturally-specific language markers.
    Returns a list of context tags.

    Args:
        text: The member's free-text input.

    Returns:
        List of context tag strings.
    """
    logger.debug("detect_cultural_context | text_length=%d", len(text))
    normalized = text.lower()
    tags: List[str] = []

    if any(re.search(p, normalized) for p in SLANG_PATTERNS):
        tags.append("slang")

    # AAVE markers
    aave_patterns = [r"\bidk\b", r"\bngl\b", r"\bfr\b", r"\bno cap\b",
                     r"\bdeadass\b", r"\bon god\b", r"\bperiodt\b"]
    if any(re.search(p, normalized) for p in aave_patterns):
        tags.append("AAVE_CODE_SWITCH")

    # LGBTQ+ context
    lgbtq_patterns = [r"\bcoming out\b", r"\bqueer\b", r"\btrans\b",
                      r"\bnonbinary\b", r"\bgender identity\b"]
    if any(re.search(p, normalized) for p in lgbtq_patterns):
        tags.append("LGBTQ_CONTEXT")

    # Minimization pattern
    min_patterns = [r"\bit'?s not that deep\b", r"\bi'?m fine\b",
                    r"\bjust tired\b", r"\bnot a big deal\b"]
    if any(re.search(p, normalized) for p in min_patterns):
        tags.append("MINIMIZATION")

    # Informal register
    sentences = [s.strip() for s in text.split(".") if s.strip()]
    avg_len = sum(len(s.split()) for s in sentences) / len(sentences) if sentences else 0
    if avg_len < 8 or text == text.lower():
        tags.append("informal")

    if not tags:
        tags = ["standard"]

    logger.info("detect_cultural_context complete | tags=%s", tags)
    return tags


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_dimension(code: str) -> str:
    prefix = code[:3]
    return {
        "HOP": "Hopelessness & Despair",
        "ISO": "Isolation & Withdrawal",
        "SHA": "Self-Harm Ideation",
        "CRS": "Crisis Escalation",
        "CCM": "Cultural Context Modifier",
    }.get(prefix, "Unknown")


# Alias — extract_shap_attributions is the same as extract_key_phrases
# kept as a separate @tool so the LLM can call it by name
@tool
def extract_shap_attributions(text: str, signals: List[dict]) -> List[dict]:
    """
    Compute SHAP-style token attributions for detected signals.
    Returns list of {span, weight, signal, label} dicts.

    Args:
        text: The original member text.
        signals: List of signal dicts returned by detect_signals.

    Returns:
        List of attribution dicts: {span, weight, signal, label}
    """
    return extract_key_phrases(text, signals)
