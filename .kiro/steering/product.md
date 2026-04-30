# Product

A multi-agent clinical risk analysis system for mental health platforms. It accepts free-text events from members (peer posts, journal entries, chats, and assessments), runs them through a pipeline of specialized AI agents, and returns a structured JSON risk assessment.

## Core Purpose

Detect clinical risk signals — hopelessness, isolation, self-harm ideation, and crisis escalation — in member-submitted text. Designed for integration into peer support platforms, digital health tools, and clinical triage workflows serving BIPOC, LGBTQIA+, and underserved youth populations.

## Key Behaviors

- **Consent-first**: Processing is blocked if `consent_active` is `false`
- **Risk tiers**: `low`, `moderate`, `high`, `crisis` — each maps to a recommended action
- **Language uncertainty routing**: Events with uncertain language detection skip LLM inference and are routed to human review
- **Fallback mode**: If Amazon Bedrock is unavailable, the pipeline falls back to rule-based regex analysis with identical output format
- **Audit trail**: Every inference is logged; high/crisis events emit an additional `flag_raised` audit entry
- **Bias monitoring**: Optional demographic context can be attached to events for fairness tracking

## Signal Taxonomy

42 clinical signals across 5 dimensions (VASL ALAP V1):
- Hopelessness & Despair (HOP-01 to HOP-08)
- Isolation & Withdrawal (ISO-01 to ISO-09)
- Self-Harm Ideation (SHA-01 to SHA-07) — always crisis tier
- Crisis Escalation (CRS-01 to CRS-06) — always high or crisis tier
- Cultural Context Modifiers (CCM-01 to CCM-12) — do NOT count toward risk tier

## User Roles

- **Members**: Submit events (no direct API access)
- **Therapists**: View member risk results via dashboard API
- **Admins**: Access org-level summaries and bias reports
- **System**: Internal service-to-service calls
