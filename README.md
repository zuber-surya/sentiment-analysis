# 🧠 Multi-Agent Risk Analysis System

A Python-based multi-agent pipeline for clinical mental health risk analysis. Accepts 4 types of member input events, processes them through a chain of specialized agents powered by **Amazon Bedrock (Claude 3 via Strands Agents)**, and returns a structured JSON risk assessment.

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
- [Amazon Bedrock & Strands Agents Integration](#amazon-bedrock--strands-agents-integration)
- [Data Models & Schemas](#data-models--schemas)
- [API Reference](#api-reference)
- [UI](#ui)
- [Output Format](#output-format)
- [Test Cases & Expected Results](#test-cases--expected-results)
- [Quick Reference — Run Commands](#quick-reference--run-commands)
- [Project Execution](#project-execution)

---

## Overview

This system analyzes free-text mental health events for clinical risk signals such as hopelessness, isolation, and self-harm ideation. It is designed for integration into peer support platforms, digital health tools, or clinical triage workflows.

**Key design principles:**
- Strands Agents + Amazon Bedrock (Claude 3) power the NLP reasoning loop
- Rule-based tools (`@tool` decorated) are called by the LLM during its reasoning
- Automatic fallback to pure regex heuristics if Bedrock is unavailable
- Modular agent design — each agent has a single responsibility
- Consent-first — processing is blocked if `consent_active` is `false`
- Structured output — every response follows a strict JSON schema

---

## Architecture

```
.env (AWS credentials)
      │
      ▼
  config.py
      │
      ▼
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
┌──────────────────────────────────────────┐
│              NLPAgent                     │
│                                           │
│  Strands Agent (BedrockModel)             │
│  ├── detect_signals(@tool)                │
│  ├── calculate_risk_tier_and_score(@tool) │
│  ├── detect_cultural_context(@tool)       │
│  └── extract_key_phrases(@tool)           │
│                                           │
│  → synthesizes structured JSON response   │
└─────────┬────────────────────────────────┘
          │  NLPResult + llm_phrases
          ▼
┌─────────────────────┐
│ ExplainabilityAgent  │  ← Formats explanation strings from LLM phrases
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
  nlp_agent.py             # Strands Agent + Bedrock NLP reasoning
  explainability_agent.py  # Key phrase formatting
  action_agent.py          # Risk tier → action mapping

/tools
  analysis_tools.py        # @tool decorated heuristic functions

/models
  schemas.py               # Pydantic input/output/internal models

/ui
  index.html               # Plain HTML frontend

app.py                     # FastAPI server + CLI test runner
config.py                  # Loads .env, exposes AWS + Bedrock config
.env                       # AWS credentials (not committed)
.env.example               # Template for .env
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
  → NLPAgent.run()             → NLPResult (+ llm_phrases)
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
    source_type = "peer-post",
    text        = "idk why I even try anymore...",
    timestamp   = "2026-04-28T10:15:00Z"
)
```

---

### 3. NLPAgent

**File:** `agents/nlp_agent.py`

**Responsibilities:**
1. Creates a `strands.Agent` backed by `BedrockModel` (Claude 3) using credentials from `config.py`
2. Registers all 4 `@tool` functions from `analysis_tools.py`
3. Sends the member text to the agent with a clinical system prompt
4. The LLM reasons over the text, calls tools in sequence, and returns structured JSON
5. Falls back to direct `_tool_func()` calls if Bedrock is unreachable

**Strands Agent reasoning loop:**
```
LLM receives: text + tool definitions
  → calls detect_signals(text)
  → calls calculate_risk_tier_and_score(signals)
  → calls detect_cultural_context(text)
  → calls extract_key_phrases(text, signals)
  → synthesizes → structured JSON response
```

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
1. Uses `llm_phrases` extracted by the Strands Agent (primary path)
2. Falls back to `extract_key_phrases._tool_func()` regex extraction if LLM phrases are absent
3. Prefixes each phrase with its signal label for human readability

**Output:** `List[str]`
```python
['[Self-Harm / Suicidal Ideation] "end it"']
```

---

### 5. ActionAgent

**File:** `agents/action_agent.py`

Maps the `risk_tier` string to a `recommended_action` string using a static lookup table.

| Risk Tier | Recommended Action |
|---|---|
| `low` | `monitor` |
| `moderate` | `schedule_followup` |
| `high` | `urgent_review` |
| `crisis` | `immediate_crisis_protocol` |

---

## Analysis Tools & Heuristic Logic

**File:** `tools/analysis_tools.py`

All detection logic lives here as `@tool` decorated functions. The Strands Agent calls these during its reasoning loop. They can also be called directly via `._tool_func()` in the fallback path.

### Signal Detection

`detect_signals(text: str) → List[dict]`

Scans lowercased text against three signal dictionaries using Python `re.search()`. One signal dict is emitted per matched signal type.

**Signal definitions:**

| Signal | Code | Confidence | Example Patterns |
|---|---|---|---|
| Hopelessness | `HOP-03` | 0.80 | `no point`, `can't continue`, `why even try`, `give up`, `worthless`, `idk why i even` |
| Isolation | `ISO-07` | 0.75 | `nobody`, `alone`, `no one cares`, `by myself`, `feel invisible` |
| Self-Harm / Suicidal Ideation | `SH-01` | 0.95 | `end it`, `unalive`, `hurt myself`, `kill myself`, `want to die`, `end my life` |

---

### Risk Tier & Score Calculation

`calculate_risk_tier_and_score(signals) → dict`

```
if SH-01 (self-harm) in signals  →  crisis,   score = 0.95
elif len(signals) >= 2           →  high,     score = 0.75
elif len(signals) == 1           →  moderate, score = 0.50
else                             →  low,      score = 0.10
```

Self-harm always overrides signal count.

---

### Key Phrase Extraction

`extract_key_phrases(text, signals) → List[str]`

Re-runs pattern matching and returns the original-case substring from the source text using `match.span()`.

---

### Cultural Context Detection

`detect_cultural_context(text) → List[str]`

| Tag | Detection Logic |
|---|---|
| `slang` | Matches: `idk`, `ngl`, `fr`, `lowkey`, `gonna`, `unalive`, etc. |
| `informal` | Average sentence length < 8 words, OR entire text is lowercase |
| `standard` | Neither slang nor informal markers detected |

---

## Amazon Bedrock & Strands Agents Integration

### How it works

The `NLPAgent` creates a `strands.Agent` with a `BedrockModel` and registers the 4 analysis tools. When `agent.run(text)` is called, the LLM:

1. Receives the member text and tool schemas
2. Decides which tools to call and in what order
3. Calls each tool, receives results, and reasons over them
4. Returns a structured JSON object matching the `RiskAnalysisOutput` schema

### Credentials flow

```
.env
  AWS_ACCESS_KEY_ID=...
  AWS_SECRET_ACCESS_KEY=...
  AWS_REGION=us-east-1
  BEDROCK_MODEL_ID=us.anthropic.claude-3-5-haiku-20241022-v1:0
       │
       ▼
  config.py  (python-dotenv loads .env at import time)
       │
       ▼
  agents/nlp_agent.py
    boto3.Session(
      aws_access_key_id=config.AWS_ACCESS_KEY_ID,
      aws_secret_access_key=config.AWS_SECRET_ACCESS_KEY,
      region_name=config.AWS_REGION
    )
    BedrockModel(model_id=config.BEDROCK_MODEL_ID, boto_session=session)
    Agent(model=bedrock_model, tools=[...])
```

### Fallback behavior

If Bedrock is unreachable (network error, invalid credentials, quota exceeded), `NLPAgent` automatically falls back to calling the `@tool` functions directly via `._tool_func()` — no LLM involved. The output format is identical.

---

## Data Models & Schemas

**File:** `models/schemas.py` — all models use **Pydantic v2**.

### Input Models

| Model | Unique Field | Text Field |
|---|---|---|
| `PeerPostEvent` | `group_id` | `text` |
| `JournalEvent` | `mood_score` | `text` |
| `ChatEvent` | `session_id` | `text` |
| `AssessmentEvent` | `response_text` | `response_text` |

### Output Model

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

Returns `{"status": "ok"}`.

### Swagger UI

Available at `http://localhost:8000/docs` — includes an **Examples** dropdown with pre-filled payloads for all 4 input types.

---

## UI

**File:** `ui/index.html` — single-page plain HTML, no framework dependencies.

**Features:**
- Tab switcher for all 4 input types
- Dynamic form with pre-filled dummy data per type
- Risk tier badge: 🟢 low / 🟡 moderate / 🟠 high / 🔴 crisis
- Risk score progress bar
- Active signals cards (code, label, confidence)
- Cultural context tags
- Explanation phrase list
- Recommended action banner
- Raw JSON toggle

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

| Input Type | Text Summary | Signals | Risk Tier | Score | Action |
|---|---|---|---|---|---|
| Peer Post | "idk why I even try anymore" | Hopelessness | moderate | 0.50 | schedule_followup |
| Journal | "Nobody ever checks on me. I feel completely alone." | Isolation | moderate | 0.50 | schedule_followup |
| Chat | "no point anymore and I feel so alone" | Hopelessness + Isolation | high | 0.75 | urgent_review |
| Assessment | "I just want to end it all" | Self-Harm | crisis | 0.95 | immediate_crisis_protocol |

---

## Quick Reference — Run Commands

```bash
# ── First-time setup ──────────────────────────────────────────────────────
python -m venv .venv                  # create virtual environment
source .venv/bin/activate             # activate (macOS/Linux)
.venv\Scripts\activate.bat            # activate (Windows CMD)
.venv\Scripts\Activate.ps1            # activate (Windows PowerShell)

pip install -r requirements.txt       # install all dependencies
cp .env.example .env                  # create env file (then fill in AWS keys)

# ── Run ───────────────────────────────────────────────────────────────────
python app.py                         # start FastAPI server → http://localhost:8000

# ── Test ──────────────────────────────────────────────────────────────────
python app.py --test                  # run all 4 CLI test cases (no server needed)

# ── Makefile shortcuts (if make is available) ─────────────────────────────
make install                          # pip install -r requirements.txt
make setup                            # copy .env.example → .env
make run                              # start the server
make test                             # run CLI test cases
make clean                            # remove __pycache__ and .pyc files
make help                             # list all available make targets
```

---

## Project Execution

### Prerequisites

- Python 3.10 or higher
- An AWS account with Amazon Bedrock access enabled
- Model access granted for `anthropic.claude-3-5-haiku` (or your chosen model) in the AWS Bedrock console

---

### Step 1 — Clone the repository

```bash
git clone https://github.com/your-org/risk-analysis-system.git
cd risk-analysis-system
```

---

### Step 2 — Create a virtual environment

```bash
# Create
python -m venv .venv

# Activate — macOS/Linux
source .venv/bin/activate

# Activate — Windows (CMD)
.venv\Scripts\activate.bat

# Activate — Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

---

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

**Installed packages:**

| Package | Version | Purpose |
|---|---|---|
| `fastapi` | 0.115.12 | REST API framework |
| `uvicorn[standard]` | 0.34.0 | ASGI server |
| `pydantic` | 2.11.3 | Schema validation |
| `strands-agents` | 0.1.6 | Strands Agent framework |
| `boto3` | 1.38.0 | AWS SDK for Bedrock |
| `python-dotenv` | 1.1.0 | Load `.env` credentials |

---

### Step 4 — Configure AWS credentials

Copy the example env file and fill in your values:

```bash
cp .env.example .env
```

Edit `.env`:

```env
AWS_ACCESS_KEY_ID=your_access_key_here
AWS_SECRET_ACCESS_KEY=your_secret_key_here
AWS_REGION=us-east-1
BEDROCK_MODEL_ID=us.anthropic.claude-3-5-haiku-20241022-v1:0
```

> **Note:** `.env` is listed in `.gitignore` and will never be committed.

**How to get AWS credentials:**
1. Go to [AWS IAM Console](https://console.aws.amazon.com/iam/)
2. Create or select a user → Security credentials → Create access key
3. Ensure the user has the `AmazonBedrockFullAccess` policy (or a scoped equivalent)

**How to enable Bedrock model access:**
1. Go to [Amazon Bedrock Console](https://console.aws.amazon.com/bedrock/)
2. Model access → Manage model access
3. Enable `Anthropic Claude 3.5 Haiku` (or your chosen model)
4. Save changes

---

### Step 5 — Start the API server

```bash
python app.py
```

Expected output:
```
INFO:     Started server process
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

---

### Step 6 — Access the application

| URL | Description |
|---|---|
| `http://localhost:8000/` | HTML UI — select input type, fill form, click Analyze |
| `http://localhost:8000/docs` | Swagger UI — use Examples dropdown to test all 4 input types |
| `http://localhost:8000/health` | Health check — returns `{"status": "ok"}` |

---

### Step 7 — Test via Swagger UI

1. Open `http://localhost:8000/docs`
2. Click `POST /analyze` → **Try it out**
3. Click the **Examples** dropdown — select any of the 4 pre-filled payloads:
   - `Peer Post - hopelessness signal`
   - `Journal - isolation signal`
   - `Chat - high risk (hopelessness + isolation)`
   - `Assessment - crisis (self-harm signal)`
4. Click **Execute**
5. View the structured JSON response in the **Response body** section

---

### Step 8 — Test via CLI (no server required)

Run all 4 built-in test cases and print JSON output:

```bash
python app.py --test
```

---

### Step 9 — Test via curl

```bash
# Peer Post
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "event_id": "evt_pg_001",
    "org_id": "org_demo",
    "member_token": "mbr_abc123",
    "group_id": "grp_support_01",
    "text": "idk why I even try anymore",
    "timestamp": "2026-04-28T10:15:00Z",
    "consent_active": true
  }'

# Assessment (crisis)
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "event_id": "evt_as_001",
    "org_id": "org_demo",
    "member_token": "mbr_abc123",
    "instrument": "PHQ8",
    "item_number": 3,
    "response_text": "I just want to end it all",
    "timestamp": "2026-04-28T09:00:00Z",
    "consent_active": true
  }'
```

---

### Fallback Mode (no AWS credentials)

If Bedrock is unavailable or credentials are not configured, the `NLPAgent` automatically falls back to rule-based regex analysis. The output format is identical — no code changes needed.

To test fallback mode, temporarily set invalid credentials in `.env` or remove the file. The pipeline will log a warning and continue:

```
WARNING: Bedrock call failed (...). Falling back to rule-based analysis.
```

---

### Troubleshooting

| Problem | Likely Cause | Fix |
|---|---|---|
| `EnvironmentError: AWS_ACCESS_KEY_ID is not set` | `.env` file missing or empty | Copy `.env.example` to `.env` and fill in values |
| `HTTP 403` from Bedrock | IAM user lacks Bedrock permissions | Attach `AmazonBedrockFullAccess` policy |
| `Could not connect to the endpoint URL` | Wrong region or Bedrock not available in region | Set `AWS_REGION=us-east-1` in `.env` |
| `ValidationException: model not found` | Model access not enabled | Enable model in Bedrock console → Model access |
| `HTTP 403` from `/analyze` | `consent_active` is `false` in payload | Set `"consent_active": true` |
| `HTTP 422` from `/analyze` | Payload missing required fields | Check input schema for the selected type |
| Port 8000 already in use | Another process on the port | Run `python app.py` with `--port 8001` or kill the existing process |
