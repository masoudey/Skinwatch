# Elderly Care Chatbot Blueprint

This document captures the canonical assets required to run the elderly-care safety chatbot end-to-end: relational schema, n8n workflow sketch, and prompt templates for elderly-facing replies and caregiver summaries.

## 1. PostgreSQL schema (chat layer)

```sql
-- Patient roster keyed by external chat identifiers
CREATE TABLE patients (
    id              SERIAL PRIMARY KEY,
    external_id     VARCHAR(64),
    name            VARCHAR(100) NOT NULL,
    age             INT,
    gender          VARCHAR(20),
    language        VARCHAR(10) DEFAULT 'en',
    conditions      TEXT,
    allergies       TEXT,
    medications     TEXT,
    caregiver_id    INT,
    preferred_channel VARCHAR(50),
    channel_handle  VARCHAR(255),
    morning_reminder  BOOLEAN DEFAULT TRUE,
    evening_reminder  BOOLEAN DEFAULT FALSE,
    is_active       BOOLEAN DEFAULT TRUE,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE caregivers (
    id              SERIAL PRIMARY KEY,
    name            VARCHAR(100) NOT NULL,
    email           VARCHAR(255),
    phone           VARCHAR(50),
    telegram_chat_id VARCHAR(255),
    preferred_channel VARCHAR(50),
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE conversations (
    id              SERIAL PRIMARY KEY,
    user_id         INT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    user_message    TEXT NOT NULL,
    assistant_reply TEXT,
    risk_level      VARCHAR(20),
    mood_score      INT,
    language        VARCHAR(10),
    source          VARCHAR(50),
    created_at      TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX idx_conversations_user_time ON conversations (user_id, created_at DESC);

CREATE TABLE reminders (
    id              SERIAL PRIMARY KEY,
    user_id         INT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    sent_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    type            VARCHAR(50) NOT NULL,
    status          VARCHAR(20) DEFAULT 'sent',
    metadata        JSONB
);
CREATE INDEX idx_reminders_user_time ON reminders (user_id, sent_at DESC);

CREATE TABLE alerts (
    id              SERIAL PRIMARY KEY,
    user_id         INT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    caregiver_id    INT REFERENCES caregivers(id),
    trigger_type    VARCHAR(50) NOT NULL,
    risk_level      VARCHAR(20),
    summary         TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    resolved        BOOLEAN DEFAULT FALSE,
    resolved_at     TIMESTAMPTZ,
    resolution_note TEXT
);
CREATE INDEX idx_alerts_user_time ON alerts (user_id, created_at DESC);
```

> In production we map these concepts to the UUID-based tables defined in `backend/db/init.sql` (JSONB columns, pgvector indices). The SQL above is kept for prototyping, migrations, or building client SDK examples.

## 2. n8n workflow – Real-time chatbot

Reference implementation lives at `automation/n8n/workflows/chatbot_realtime.json`. The flow is:

1. **Webhook trigger**: receives `{ user_id, text }` payloads from Telegram/Twilio/web.
2. **Postgres (Get Patient Profile)**: fetches patient + caregiver contact from `patients`/`caregivers`.
3. **HTTP Request (Get Knowledge)**: calls FastAPI `/rag/search` with the message and patient ID.
4. **Set node**: injects patient profile, guardrails, and retrieved snippets into the user prompt template.
5. **OpenAI Chat node**: calls GPT (or vLLM) with the system prompt + user prompt.
6. **Function node**: enforces JSON parsing; falls back to a safe canned reply if parsing fails.
7. **Postgres (Log Conversation)**: inserts rows into `conversations`.
8. **IF node**: branches on `risk_level`.
9. **HTTP Response / Channel adapters**: return the assistant reply to the chat surface.
10. **Postgres (Create Alert) + Email/Telegram nodes**: notify caregivers for urgent cases and log into `alerts`.

Swap credentials and HTTP nodes as needed (Twilio WhatsApp, Telegram Bot API, etc.).

### MCP option
Instead of wiring SQL + bespoke endpoints per node, you can call the MCP façade:
- `GET /mcp/tools` → discover tool schemas (medical_records.query, guideline.search, guardrails.check, careplan.write, automations.log).
- `POST /mcp/run/guideline.search` from n8n → returns curated snippets (replacing `HTTP Request -> /rag/search`).
- `POST /mcp/run/guardrails.check` → get deterministic rule hits before invoking LLM.
This keeps the workflows thin while leveraging the same guardrail logic used by the FastAPI orchestrator and any other MCP-compatible agents.

## 3. Prompt templates

The following prompt assets are stored under `backend/agent/planner/prompts/` for reuse:

- `system.md`: core system instructions for SkinWatch responses.
- `policy.md`: safety policy (no diagnosis, escalation rules).
- `response.md`: response template + JSON output format.
- `refusal.md`: refusal/escalation wording patterns.

Use these templates in Set nodes, FastAPI prompt builders, or fine-tuning data generation to keep tone and schema consistent across modalities.
