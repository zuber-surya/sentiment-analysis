# Project Structure

## Top-Level Layout

```
app.py              # FastAPI app, all route definitions, CLI test runner
config.py           # Loads .env, exposes all config as typed module-level constants
logger_config.py    # Logging setup — called once at import time by config.py
requirements.txt    # Pinned dependencies
Makefile            # Dev shortcuts (install, run, test, lint, clean)
.env                # AWS credentials — never committed
.env.example        # Template for .env
```

## Directories

### `agents/`
One class per agent, each with a single responsibility. All agents are instantiated by `SuperAgent`.

| File | Class | Role |
|---|---|---|
| `super_agent.py` | `SuperAgent` | Pipeline orchestrator. Owns batch (`run`) and streaming (`run_streaming`) modes. Calls all sub-agents in sequence. |
| `preprocessing_agent.py` | `PreprocessingAgent` | Type detection, Pydantic validation, consent check, text normalization → `NormalizedEvent` |
| `nlp_agent.py` | `NLPAgent` | Strands Agent + Bedrock inference. Falls back to rule-based tools if Bedrock fails. |
| `explainability_agent.py` | `ExplainabilityAgent` | Formats LLM key phrases into human-readable explanation strings |
| `action_agent.py` | `ActionAgent` | Maps `risk_tier` → `recommended_action` via static lookup |

### `tools/`
`analysis_tools.py` — all `@tool`-decorated heuristic functions used by the Strands Agent:
- `detect_signals(text)` — regex-based signal detection
- `calculate_risk_tier_and_score(signals)` — tier/score logic
- `detect_cultural_context(text)` — slang/register tagging
- `extract_key_phrases(text, signals)` — span extraction

These are also called directly in fallback mode (bypassing the LLM).

### `models/`
`schemas.py` — all Pydantic v2 models:
- **Input**: `PeerPostEvent`, `JournalEvent`, `ChatEvent`, `AssessmentEvent`
- **Internal**: `NormalizedEvent`, `ActiveSignal`, `ShapAttribution`, `NLPResult`, `PipelineStep`, `PipelineLog`
- **Output**: `RiskAnalysisOutput`
- **Dashboard**: `ReviewAction`

### `auth/`
| File | Purpose |
|---|---|
| `jwt_handler.py` | JWT creation and verification (`get_current_token` FastAPI dependency) |
| `rbac.py` | `require_role(*roles)` and `require_org_access(org_id)` FastAPI dependency factories |

### `audit/`
`trail.py` — `AuditTrail.log(event_type, ...)` writes structured JSON entries to S3 (or local logger fallback). Never includes raw member text. Entries include a SHA-256 integrity checksum.

### `store/`
`result_store.py` — in-memory result store (dict-backed). Interface is designed to be drop-in replaceable with a database. Stores up to 200 results per member. Provides `save_result`, `get_member_results`, `get_org_summary`, `get_risk_trend`, `save_review`.

### `monitoring/`
`bias_tracker.py` — in-memory FPR/FNR counters by demographic subgroup. Alert thresholds: FPR > 0.15, FNR > 0.20. Exposes `get_bias_report()` and `get_prometheus_metrics()`.

### `ui/`
`index.html` — single-file plain HTML frontend. No framework. Served at `GET /`.

## Key Conventions

- **Config access**: Always use `config.*` constants, never `os.getenv()` directly
- **Pydantic v2**: Use `model_dump()` and `model_dump_json()`, not `.dict()` or `.json()`
- **Agent outputs**: Sub-agents return `(result, steps: List[PipelineStep])` tuples; `SuperAgent` assembles the final `RiskAnalysisOutput`
- **Error handling**: Audit and bias tracker errors are non-fatal — always caught and logged as warnings, never allowed to fail the main pipeline
- **No PHI in logs**: Raw member text is never written to logs or audit entries
- **Consent gate**: `PreprocessingAgent` raises `PermissionError` if `consent_active` is `false`; `SuperAgent` does not need to re-check
- **Streaming**: `SuperAgent.run_streaming()` yields SSE-formatted strings; event types are `step`, `result`, `error`, `done`
- **Fallback**: `ENABLE_FALLBACK=true` (default) allows rule-based analysis when Bedrock is unavailable; `false` raises `RuntimeError` instead
