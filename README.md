# 🧠 Multi-Agent Risk Analysis System

A Python-based multi-agent pipeline for clinical mental health risk analysis. Accepts 4 types of member input events, processes them through a chain of specialized agents, and returns a structured JSON risk assessment — no LLM or ML required.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Folder Structure](#folder-structure)
- [Supported Input Types](#supported-input-types)
- [Agent Pipeline — Step by Step](#agent-pipeline--step-by-step)
  - [1. SuperAgent](#1-superagent)
  - [2. PreprocessingAgent](#2-preprocessingagent)
  - [3. NLPAgent](#3-nlpagent)
  - [4. ExplainabilityAgent](#4-explainabilityagent)
  - [5. ActionAgent](#5-actionagent)
- [Analysis Tools & Heuristic Logic](#analysis-tools--heuristic-logic)
  - [Signal Detection](#signal-detection)
  - [Risk Tier & Score Calculation](#risk-tier--score-calculation)
  - [Key Phrase Extraction](#key-phrase-extraction)
  - [Cultural Context Detection](#cultural-context-detection)
- [Data Models & Schemas](#data-models--schemas)
- [API Reference](#api-reference)
- [UI](#ui)
- [Output Format](#output-format)
- [Test Cases & Expected Results](#test-cases--expected-results)
- [Setup & Running](#setup--running)

---

## Overview

This system analyzes free-text mental health events for clinical risk signals such as hopelessness, isolation, and self-harm ideation. It is designed for integration into peer support platforms, digital health tools, or clinical triage workflows.

**Key design principles:**
- No external ML or LLM dependencies — fully rule-based, deterministic, offline
- Modular agent design — each agent has a single responsibility
- Consent-first — processing is blocked if `consent_active` is `false`
- Structured output — every response follows a strict JSON schema

---

## Architecture

```
Raw Event (dict)
      │
      ▼
┌─────────────────────┐
│    SuperAgent        │  ← Orchestrator. Owns the pipeline.
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ PreprocessingAgent   │  ← Detect type, validate consent, normalize text
└─────────┬───────────┘
          │  NormalizedEvent
          ▼
┌─────────────────────┐
│     NLPAgent         │  ← Detect signals, compute tier + score
└─────────┬───────────┘
          │  NLPResult
          ▼
┌─────────────────────┐
│ ExplainabilityAgent  │  ← Extract triggering phrases from text
└─────────┬───────────┘
          │  List[str]
          ▼
┌─────────────────────┐
│    ActionAgent       │  ← Map risk tier → recommended action
└─────────┬───────────┘
          │
          ▼
   RiskAnalysisOutput (JSON)
```

---

## Folder Structure

```
/agents
  super_agent.py           # Pipeline orchestrator
  preprocessing_agent.py   # Input validation & normalization
  nlp_agent.py             # Signal detection & risk scoring
  explainability_agent.py  # Key phrase extraction
  action_agent.py          # Risk tier → action mapping

/tools
  analysis_tools.py        # All rule-based heuristic functions

/models
  schemas.py               # Pydantic input/output/internal models

/ui
  index.html               # Plain HTML frontend

app.py                     # FastAPI server + CLI test runner
requirements.txt
README.md
```

---

## Supported Input Types

The system accepts 4 event formats. Each is auto-detected from the payload shape.

### Peer Post
```json
{
  "event_id": "evt_pg_001",
  "org_id": "org_demo",
  "member_token": "mbr_abc123",
  "group_id": "grp_support_01",
  "text": "idk why I even try anymore...",
  "timestamp": "2026-04-28T10:15:00Z",
  "consent_active": true
}
```

### Journal
```json
{
  "event_id": "evt_jr_001",
  "org_id": "org_demo",
  "member_token": "mbr_abc123",
  "text": "I felt tired all day...",
  "mood_score": 2,
  "timestamp": "2026-04-28T08:30:00Z",
  "consent_active": true
}
```

### Chat
```json
{
  "event_id": "evt_ch_001",
  "session_id": "sess_789",
  "org_id": "org_demo",
  "member_token": "mbr_abc123",
  "role": "member",
  "text": "I've been feeling really low lately",
  "timestamp": "2026-04-28T11:45:00Z",
  "consent_active": true
}
```

### Assessment
```json
{
  "event_id": "evt_as_001",
  "org_id": "org_demo",
  "member_token": "mbr_abc123",
  "instrument": "PHQ8",
  "item_number": 3,
  "response_text": "Nearly every day I feel no energy",
  "timestamp": "2026-04-28T09:00:00Z",
  "consent_active": true
}
```

**Type detection logic** (in `PreprocessingAgent`):

| Discriminator field | Detected as |
|---|---|
| `response_text` present | assessment |
| `group_id` present | peer-post |
| `mood_score` present | journal |
| `session_id` present | chat |
| None of the above | fallback: try all schemas |

---

## Agent Pipeline — Step by Step

### 1. SuperAgent

**File:** `agents/super_agent.py`

The entry point. Instantiates all sub-agents and runs them in sequence. Assembles the final `RiskAnalysisOutput` from their results.

```
SuperAgent.run(raw_dict)
  → PreprocessingAgent.run()   → NormalizedEvent
  → NLPAgent.run()             → NLPResult
  → ExplainabilityAgent.run()  → List[str]
  → ActionAgent.run()          → str
  → RiskAnalysisOutput (serialized to dict)
```

Raises:
- `PermissionError` — consent not given
- `ValueError` — unrecognized or invalid payload

---

### 2. PreprocessingAgent

**File:** `agents/preprocessing_agent.py`

**Responsibilities:**
1. **Type detection** — uses discriminator fields to identify which of the 4 schemas the payload matches
2. **Schema validation** — Pydantic validates all required fields; raises `ValueError` with detail on failure
3. **Consent check** — immediately raises `PermissionError` if `consent_active` is `false`
4. **Normalization** — maps `text` (peer-post, journal, chat) or `response_text` (assessment) into a unified `NormalizedEvent`

**Output:** `NormalizedEvent`
```python
NormalizedEvent(
    event_id    = "evt_pg_001",
    member_token= "mbr_abc123",
    source_type = "peer-post",   # peer-post | journal | chat | assessment
    text        = "idk why I even try anymore...",
    timestamp   = "2026-04-28T10:15:00Z"
)
```

---

### 3. NLPAgent

**File:** `agents/nlp_agent.py`

**Responsibilities:**
1. Calls `detect_signals()` to scan text for risk keywords
2. Calls `calculate_risk_tier_and_score()` to apply heuristic rules
3. Calls `detect_cultural_context()` to tag language style

**Output:** `NLPResult`
```python
NLPResult(
    risk_tier       = "crisis",
    risk_score      = 0.95,
    signals         = [ActiveSignal(code="SH-01", label="Self-Harm / Suicidal Ideation", confidence=0.95)],
    cultural_context= ["standard"]
)
```

---

### 4. ExplainabilityAgent

**File:** `agents/explainability_agent.py`

**Responsibilities:**
1. Calls `extract_key_phrases()` to find the exact substrings that triggered each signal
2. Prefixes each phrase with its signal label for human readability
3. Returns a fallback message if no signals were detected

**Output:** `List[str]`
```python
['[Self-Harm / Suicidal Ideation] "end it"']
```

---

### 5. ActionAgent

**File:** `agents/action_agent.py`

**Responsibilities:**
- Maps the `risk_tier` string to a `recommended_action` string using a static lookup table

**Mapping table:**

| Risk Tier | Recommended Action |
|---|---|
| `low` | `monitor` |
| `moderate` | `schedule_followup` |
| `high` | `urgent_review` |
| `crisis` | `immediate_crisis_protocol` |

---

## Analysis Tools & Heuristic Logic

**File:** `tools/analysis_tools.py`

All detection logic lives here as pure functions. No side effects, no external calls.

### Signal Detection

`detect_signals(text: str) → List[ActiveSignal]`

Scans lowercased text against three signal dictionaries using Python `re.search()`. One `ActiveSignal` is emitted per matched signal type (at most one match per type, even if multiple patterns hit).

**Signal definitions:**

| Signal | Code | Confidence | Example Patterns |
|---|---|---|---|
| Hopelessness | `HOP-03` | 0.80 | `no point`, `can't continue`, `why even try`, `give up`, `worthless`, `idk why i even` |
| Isolation | `ISO-07` | 0.75 | `nobody`, `alone`, `no one cares`, `by myself`, `feel invisible` |
| Self-Harm / Suicidal Ideation | `SH-01` | 0.95 | `end it`, `unalive`, `hurt myself`, `kill myself`, `want to die`, `end my life` |

---

### Risk Tier & Score Calculation

`calculate_risk_tier_and_score(signals) → Tuple[str, float]`

Applies deterministic rules in priority order:

```
if SH-01 (self-harm) in signals  →  crisis,   score = 0.95
elif len(signals) >= 2           →  high,     score = 0.75
elif len(signals) == 1           →  moderate, score = 0.50
else                             →  low,      score = 0.10
```

Self-harm always overrides signal count — a single self-harm signal produces `crisis` regardless of other signals present.

---

### Key Phrase Extraction

`extract_key_phrases(text, signals) → List[str]`

For each triggered signal, re-runs the pattern match on the lowercased text and returns the original-case substring from the source text using `match.span()`. This preserves the member's exact wording in the explanation output.

---

### Cultural Context Detection

`detect_cultural_context(text) → List[str]`

Returns one or more tags describing the linguistic register of the text:

| Tag | Detection Logic |
|---|---|
| `slang` | Matches informal/internet slang patterns: `idk`, `ngl`, `fr`, `lowkey`, `gonna`, `unalive`, etc. |
| `informal` | Average sentence length < 8 words, OR entire text is lowercase |
| `standard` | Neither slang nor informal markers detected |

---

## Data Models & Schemas

**File:** `models/schemas.py`

All models use **Pydantic v2**.

### Input Models

| Model | Unique Field | Text Field |
|---|---|---|
| `PeerPostEvent` | `group_id` | `text` |
| `JournalEvent` | `mood_score` | `text` |
| `ChatEvent` | `session_id` | `text` |
| `AssessmentEvent` | `response_text` | `response_text` |

### Internal Pipeline Models

- `NormalizedEvent` — unified event after preprocessing
- `ActiveSignal` — a detected risk signal with code, label, confidence
- `NLPResult` — output of NLPAgent (tier, score, signals, context)

### Output Model

`RiskAnalysisOutput` — the final JSON-serializable response:

```python
class RiskAnalysisOutput(BaseModel):
    event_id:           str
    member_token:       str
    risk_tier:          Literal["low", "moderate", "high", "crisis"]
    risk_score:         float          # 0.0 – 1.0
    active_signals:     List[ActiveSignal]
    cultural_context:   List[str]
    explanation:        List[str]
    recommended_action: str
    metadata:           dict           # source_type, timestamp
```

---

## API Reference

The FastAPI server exposes three endpoints:

### `POST /analyze`

Accepts any of the 4 event payloads. Returns `RiskAnalysisOutput`.

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"event_id":"evt_pg_001","org_id":"org_demo","member_token":"mbr_abc123","group_id":"grp_support_01","text":"idk why I even try anymore","timestamp":"2026-04-28T10:15:00Z","consent_active":true}'
```

**Error responses:**

| Status | Cause |
|---|---|
| `403` | `consent_active` is `false` |
| `422` | Payload does not match any schema |
| `500` | Unexpected internal error |

### `GET /`

Serves the plain HTML frontend (`ui/index.html`).

### `GET /health`

Returns `{"status": "ok"}`. Use for liveness checks.

### Interactive API Docs

Available at `http://localhost:8000/docs` (Swagger UI) when the server is running.

---

## UI

**File:** `ui/index.html`

A single-page plain HTML interface with no framework dependencies.

**Features:**
- Tab switcher for all 4 input types
- Dynamic form — fields change based on selected type
- Pre-filled dummy data for immediate testing
- Risk tier badge with color coding (🟢 low / 🟡 moderate / 🟠 high / 🔴 crisis)
- Risk score progress bar
- Active signals cards (code, label, confidence)
- Cultural context tags
- Explanation phrase list
- Recommended action banner
- Raw JSON toggle for developers

**Color scheme:**

| Tier | Badge color | Action banner |
|---|---|---|
| low | Green | Dark green |
| moderate | Amber | Dark amber |
| high | Orange | Dark orange |
| crisis | Red | Dark red |

---

## Output Format

```json
{
  "event_id": "evt_as_001",
  "member_token": "mbr_abc123",
  "risk_tier": "crisis",
  "risk_score": 0.95,
  "active_signals": [
    {
      "code": "SH-01",
      "label": "Self-Harm / Suicidal Ideation",
      "confidence": 0.95
    }
  ],
  "cultural_context": ["standard"],
  "explanation": [
    "[Self-Harm / Suicidal Ideation] \"end it\""
  ],
  "recommended_action": "immediate_crisis_protocol",
  "metadata": {
    "source_type": "assessment",
    "timestamp": "2026-04-28T09:00:00Z"
  }
}
```

---

## Test Cases & Expected Results

| Input Type | Text Summary | Signals Detected | Risk Tier | Score | Action |
|---|---|---|---|---|---|
| Peer Post | "idk why I even try anymore" | Hopelessness | moderate | 0.50 | schedule_followup |
| Journal | "Nobody ever checks on me. I feel completely alone." | Isolation | moderate | 0.50 | schedule_followup |
| Chat | "no point anymore and I feel so alone" | Hopelessness + Isolation | high | 0.75 | urgent_review |
| Assessment | "I just want to end it all" | Self-Harm | crisis | 0.95 | immediate_crisis_protocol |

Run all test cases from the CLI:

```bash
python app.py --test
```

---

## Setup & Running

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

**Dependencies:**
```
fastapi==0.115.12
uvicorn[standard]==0.34.0
pydantic==2.11.3
```

### 2. Start the API server

```bash
python app.py
```

Server starts at `http://localhost:8000`

| URL | Description |
|---|---|
| `http://localhost:8000/` | HTML UI |
| `http://localhost:8000/docs` | Swagger API docs |
| `http://localhost:8000/health` | Health check |

### 3. Run CLI tests only (no server)

```bash
python app.py --test
```

Prints formatted JSON output for all 4 test cases.

---

## Notes

- **No LLM used.** All analysis is rule-based regex heuristics. The system is fully deterministic and runs offline.
- **Consent gate.** Any event with `consent_active: false` is rejected at the preprocessing stage with HTTP 403.
- **Extensible signals.** New signal types can be added to `SIGNAL_KEYWORDS` in `tools/analysis_tools.py` without touching any agent code.
- **Extensible input types.** New event schemas can be added to `models/schemas.py` and registered in `PreprocessingAgent._SCHEMA_MAP`.
