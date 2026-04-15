# CLAUDE.md — SkinWatch

## Project Overview

SkinWatch is a safety-aware multimodal dermatology triage assistant for older adults. It combines patient history, skin photos, voice notes, and text to deliver grounded triage guidance with deterministic safety guardrails. **This is not a diagnostic tool** — it provides triage-level guidance only.

## Quick Reference

```bash
# Setup
cp .env.example .env
python -m venv .venv && source .venv/bin/activate
pip install -e .[dev]

# Run tests
pytest

# Lint
ruff check backend ml

# Dev server
make dev
# or: uvicorn backend.api.app.main:app --reload

# Full stack (Docker)
docker compose up --build

# Database init
psql $DATABASE_URL < backend/db/init.sql
alembic upgrade head

# Ingest RAG guidelines
python -m knowledge.ingest.ingest_docs --guideline-dir knowledge/sources/dermatology_guides

# CI quality gate
python -m backend.eval.harness --ci-gate
```

## Tech Stack

- **Backend**: Python 3.11+, FastAPI, Pydantic v2, SQLAlchemy 2.0, Alembic
- **Database**: PostgreSQL 16 (Neon) + pgvector
- **Agent**: LangGraph (default) or OpenAI Agents (set via `AGENT_RUNTIME`)
- **RAG**: pgvector similarity search + LangChain
- **ML**: Hugging Face transformers, vLLM, ONNX Runtime, MLflow
- **Frontend**: React 19 + TypeScript + Vite + Tailwind CSS
- **Infra**: Docker Compose (local), Kubernetes (prod), GitHub Actions CI
- **Observability**: OpenTelemetry → Prometheus, Grafana, Loki, Tempo
- **Async Jobs**: Temporal workflows
- **Storage**: MinIO (local) / S3 (prod)

## Project Structure

```
backend/
  api/           # FastAPI routes, schemas, auth (JWT)
  agent/         # LangGraph state machine, NLU, guardrails, RAG, tools, runtime
  db/            # DDL (init.sql), Alembic migrations, SQLAlchemy models
  eval/          # Quality gate harness & metrics
  mcp/           # Model Context Protocol server & tool registry
  observability/ # Logging, tracing, metrics (OTEL)
  workers/       # Temporal workflows
  tests/         # Unit & integration tests
ml/
  training/      # Fine-tuning: LLM (Llama/PEFT), vision, audio, NLU
  inference/     # Serving (vLLM, Triton), pipelines, ONNX export, quantization
  evaluation/    # Audio, vision, NLU, RAG, end-to-end evals
  labeling/      # Data validation, synthetic data, active learning
  registry/      # MLflow model registry
frontend/
  web/           # React caregiver console
  mobile/        # React Native (MVP)
knowledge/
  sources/       # Curated dermatology guidelines (NICE, NHS, CDC)
  ingest/        # Embedding pipeline → pgvector
infra/
  docker/        # Dockerfiles
  k8s/           # Kubernetes base + staging/prod overlays
  terraform/     # IaC scaffolding
docs/            # Architecture, safety, threat model, runbooks, SLOs
```

## Code Conventions

- **Linter**: Ruff (line-length 100, Python 3.11 target, rules: E, F, I, UP, B, C4)
- **Testing**: pytest + pytest-asyncio; tests live in `backend/tests/`, `backend/api/tests/`, `backend/mcp/tests/`
- **Imports**: isort-compatible ordering via Ruff
- **Validation**: Pydantic v2 models for all API schemas
- **Migrations**: Alembic in `backend/db/migrations/`

## Key Architectural Patterns

- **Guardrails-first**: Deterministic YAML rule packs in `backend/agent/guardrails/` enforce red-flag detection, contraindication checks, image quality, and reading grade — these run before/after LLM generation
- **Dual agent runtimes**: LangGraph (default) and OpenAI Agents, selected via `AGENT_RUNTIME` env var
- **Multimodal fusion**: Late fusion prompt combining text + vision descriptors + ASR transcription
- **RAG pipeline**: Patient timeline + curated clinical guidelines from pgvector
- **MCP integration**: Tool registry with approval hooks for external agents

## Quality Gates (CI)

The eval harness (`backend/eval/harness.py`) enforces:
- Red-flag recall ≥ 0.98
- Triage accuracy on 300+ public cases
- Reading level ≤ 7 (Flesch-Kincaid)
- Schema validity ≥ 0.9
- Latency p95 compliance
- Tool success rate

## Data Policy

- **Public datasets only**: ISIC, Derm7pt, Common Voice 17, Medical Meadow
- **No synthetic patient data** in training
- **Guidelines**: NICE, NHS, CDC — ingested via RAG pipeline

## Important Environment Variables

See `.env.example` for the full list. Key ones:
- `AGENT_RUNTIME` — `langgraph` (default) or `openai_agents`
- `DATABASE_URL` — Postgres connection string
- `LLM_URL` / `LLM_MODEL_ID` — LLM endpoint
- `VLM_URL` — Vision model endpoint
- `WHISPER_URL` — ASR endpoint
- `RAG_BACKEND` — `langchain` or `postgres`
- `OTEL_ENABLED` — Toggle OpenTelemetry tracing
- `TEMPORAL_ENABLED` — Toggle Temporal workflows

## Safety-Critical Notes

- Always preserve guardrail logic in `backend/agent/guardrails/` — never bypass safety checks
- Red-flag recall threshold (0.98) is a hard gate; do not lower it
- Triage responses must stay within clinical scope defined in `docs/clinical-scope.md`
- Privacy/GDPR requirements documented in `docs/data-privacy-gdpr.md`
