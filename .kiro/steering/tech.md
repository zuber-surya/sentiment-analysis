# Tech Stack

## Language & Runtime
- Python 3.10+
- Virtual environment: `.venv/`

## Frameworks & Libraries

| Package | Version | Role |
|---|---|---|
| `fastapi` | 0.115.12 | REST API framework |
| `uvicorn[standard]` | 0.34.0 | ASGI server |
| `pydantic` | 2.11.3 | Schema validation (v2 — use `model_dump()`, not `.dict()`) |
| `strands-agents` | 0.1.6 | Strands Agent framework for LLM tool-calling loops |
| `boto3` | 1.38.0 | AWS SDK — Bedrock, S3 |
| `python-dotenv` | 1.1.0 | Load `.env` at import time via `config.py` |
| `langdetect` | 1.0.9 | Language detection in preprocessing |
| `python-jose[cryptography]` | 3.3.0 | JWT encoding/decoding |
| `passlib[bcrypt]` | 1.7.4 | Password hashing |

## AWS Services
- **Amazon Bedrock** — Claude 3.5 Haiku (`us.anthropic.claude-3-5-haiku-20241022-v1:0` default) for NLP inference
- **S3** — Audit trail storage (WORM-compatible, AES-256 SSE); falls back to local logging if `AUDIT_S3_BUCKET` is unset
- **Bedrock Guardrails** — Optional; enabled via `BEDROCK_GUARDRAIL_ID` in `.env`

## Configuration
All config is loaded from `.env` via `config.py`. Never import `os.getenv` directly — always use `config.*` constants.

Key env vars:
```
AWS_ACCESS_KEY_ID
AWS_SECRET_ACCESS_KEY
AWS_REGION              # default: us-east-1
AWS_SESSION_TOKEN       # optional, for temporary credentials
BEDROCK_MODEL_ID        # default: us.anthropic.claude-3-5-haiku-20241022-v1:0
BEDROCK_GUARDRAIL_ID    # optional
BEDROCK_GUARDRAIL_VERSION  # default: 1
ENABLE_FALLBACK         # default: true — falls back to rule-based if Bedrock fails
AUDIT_S3_BUCKET         # optional — if unset, audit logs go to local logger
AUDIT_S3_PREFIX         # default: audit-trail/
JWT_SECRET_KEY
JWT_ALGORITHM           # default: HS256
JWT_EXPIRY_MINUTES      # default: 60
```

## Linting
`ruff` is the linter. Not in `requirements.txt` — install separately if needed.

## Common Commands

```bash
# First-time setup
python -m venv .venv
source .venv/bin/activate          # macOS/Linux
.venv\Scripts\Activate.ps1         # Windows PowerShell
pip install -r requirements.txt
cp .env.example .env               # then fill in AWS credentials

# Run server
python app.py                      # starts FastAPI on http://localhost:8000

# Run CLI tests (no server, no AWS required in fallback mode)
python app.py --test

# Makefile shortcuts
make install    # pip install -r requirements.txt
make setup      # copy .env.example → .env
make run        # start server
make test       # run CLI test cases
make lint       # ruff check .
make clean      # remove __pycache__ and .pyc files
```

## API Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| `POST` | `/analyze` | None | Batch risk analysis |
| `POST` | `/analyze/stream` | None | SSE streaming analysis |
| `POST` | `/auth/token` | None | Issue JWT (dev/test) |
| `GET` | `/v1/results/member/{token}` | therapist/admin/system | Member risk history |
| `GET` | `/v1/admin/summary/{org_id}` | admin/system | Org risk summary |
| `POST` | `/v1/review/action` | therapist/admin/system | Record clinician review |
| `GET` | `/v1/admin/bias-report` | admin/system | Bias monitoring report |
| `GET` | `/health` | None | Health check |
| `GET` | `/` | None | HTML UI |
| `GET` | `/docs` | None | Swagger UI |
