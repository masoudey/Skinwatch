# SkinWatch

Safety-aware multimodal dermatology triage & self-care assistant. Combines patient history, photos, voice notes, and text inputs to output grounded triage guidance with deterministic guardrails.

## Features
- FastAPI gateway with auth, media presign, medical records CRUD, and `/chat/triage` orchestration.
- LangGraph agent flow with NLU, clarification routing, and RAG.
- Runtime switch via `AGENT_RUNTIME=langgraph|openai_agents` with shared tool interface.
- `openai_agents` runtime now runs a bounded planner/act/observe/critic loop with checkpointing.
- Deterministic rule packs (red flags, contraindications, image quality, reading-grade constraints).
- NLU intent/NER with confidence threshold and clarification prompts.
- Retrieval layer over Postgres JSONB + pgvector guidelines.
- MCP toolkit with tools, resources, prompts, and approval hooks.
- Temporal workflows for notify/followup/escalation (`/notify/workflow` + worker service).
- OpenTelemetry tracing for FastAPI + HTTPX + SQLAlchemy export to OTLP collector.
- Eval quality gates for red-flag recall, tool success, latency p95, and schema-valid rate.
- Agentic eval gates for loop completion, step-budget compliance, and approval-policy compliance.
- Multimodal training scripts for text (Llama), vision, audio, and fusion.
- Docker Compose stack (API + stub multimodal engine + MinIO + n8n).
- MCP tool catalog for external automation/agents.

## Quick start
```bash
cp .env.example .env  # contains the Neon Postgres URI
python -m venv .venv && source .venv/bin/activate
pip install -e .[dev]
pytest
uvicorn backend.api.app.main:app --reload
```
Visit `http://localhost:8000/docs` for OpenAPI.

Run quality gates:
```bash
python -m backend.eval.harness --ci-gate
```

## Docker Compose
```bash
cp .env.example .env
docker compose up --build
```
Services:
- `api` -> FastAPI server on `localhost:8000`.
- `multimodal-engine` -> stub endpoints for `vision`, `asr`, `generate` (replace with Qwen2-VL/Whisper/Llama services later).
- `minio` -> object storage for media uploads.
- `web` -> React + Tailwind caregiver console on `localhost:4173` (served via Nginx).
- `n8n` -> optional automation instance mounting `automation/n8n/workflows`.
- `temporal-worker` -> Temporal worker for notify/followup/escalation workflows.
Postgres runs in Neon; connection baked into `.env` and Compose env.
Temporal server should be reachable via `TEMPORAL_TARGET_HOST` (for Docker on macOS, `host.docker.internal:7233`).

## Hugging Face Spaces
Use `infra/docker/hf_space/Spacefile` and `infra/docker/api.Dockerfile` inside a Docker Space. Configure secrets (`DATABASE_URL`, `JWT_SECRET`, `LLM_URL`, `VLM_URL`, `WHISPER_URL`) in the Space settings. FastAPI docs render at `/docs` once the container starts.

## Repository map
```
backend/             FastAPI app + agent logic + MCP server
  api/app/           FastAPI entrypoint, routes, schemas
  agent/             NLU, guardrails, RAG, tools, memory
  db/                DDL + migrations + repository helpers
knowledge/           Curated guidelines + ingestion pipeline
ml/                  Training, evaluation, and model registry
automation/          n8n workflows and webhook handlers
infra/               Docker, K8s, Terraform scaffolding
docs/                Architecture, safety, and runbooks
frontend/            Web/mobile clients
scripts/             Dev and maintenance scripts
```

## Datasets policy
- **Text**: `StanfordAIMI/medical_meadow`, `curai/curai-consultations`, `allenai/medmcqa` for triage-style Q/A.
- **Vision**: ISIC 2019 + Derm7pt (skin/wound descriptors) for VLM descriptor alignment.
- **Audio**: Mozilla Common Voice 17 (English) + triage-ready speech corpora (e.g., `medical-speech/urat`).
- **Guidelines**: NICE, NHS, CDC public handbooks (curated + cited, never synthetic). Markdown lives in `knowledge/sources/dermatology_guides/` and is embedded into Postgres using `knowledge/ingest/ingest_docs.py`.
Synthetic datasets are explicitly avoided per requirement.

### Guideline ingestion (RAG)
1. Ensure Postgres has the `guideline_chunks` table (see `backend/db/init.sql`) and pgvector extension enabled.
2. Populate embeddings from curated markdown:
   ```bash
   python -m knowledge.ingest.ingest_docs --guideline-dir knowledge/sources/dermatology_guides
   ```
3. The API will now pull guideline snippets via pgvector similarity during `/chat/triage`.

LangChain option (separate vectorstore tables):
```bash
pip install -e .[langchain]
python -m knowledge.ingest.ingest_docs --guideline-dir knowledge/sources/dermatology_guides --backend langchain --file-types md,pdf --reset
```

## Multimodal training workflows
Each modality has a dedicated entrypoint under `ml/training/` that references only public, clinician-vetted datasets.

- **Text (Llama-3 full fine-tune + vLLM)**:
  1) Clean + chunk guidelines: `python -m ml.training.llm.clean_and_chunk --raw-dir knowledge/sources/dermatology_guides --out-dir data/knowledge_base_clean`
  2) Build SFT data: `python -m ml.training.llm.make_sft_from_docs --clean-dir data/knowledge_base_clean --seed-qa data/seed_qa.json --out data/sft.jsonl`
  2b) Local LoRA SFT (Mac): `python -m ml.training.llm.sft_full_finetune --data data/sft.jsonl --output models/llama_sft_lora --mode local`
  3) Full SFT (cloud): `python -m ml.training.llm.sft_full_finetune --data data/sft.jsonl --base meta-llama/Meta-Llama-3.1-8B-Instruct --output models/llama_sft_full --mode cloud --max-seq-len 2048`
  4) Optional DPO (cloud): `python -m ml.training.llm.dpo_train --data data/dpo.jsonl --base models/llama_sft_full --output models/llama_dpo --mode cloud --max-length 2048`
  5) Ingest guidelines into Postgres/pgvector for retrieval: `python -m knowledge.ingest.ingest_docs --guideline-dir knowledge/sources/dermatology_guides`
  6) Serve via vLLM/TGI and set `LLM_URL`/`LLM_MODEL_ID`.
- **Vision (Qwen2-VL)**:
  ```bash
  python -m ml.training.vision.train_descriptors --dataset isic2019 --max-samples 5000
  ```
- **Audio (Whisper ASR)**:
  ```bash
  python -m ml.training.audio.train_paralinguistics --dataset common_voice_en --epochs 4
  ```
- **Fusion router (triage classifier over embeddings)**:
  ```bash
  python -m ml.training.fusion.train_fusion_router --dataset ml/data/raw/fusion/fusion_cases.jsonl
  ```

## n8n automations
- Import `automation/n8n/workflows/chatbot_realtime.json` for the inbound chat flow.
- Import `automation/n8n/workflows/daily_reminder.json` for scheduled check-ins.
- Import `automation/n8n/workflows/skincare_triage_followup.json` for nightly health checks and ingestion.

## Model Context Protocol (MCP)
- Set `ENABLE_MCP=true` in `.env` to expose the toolkit.
- `GET /mcp/tools` lists available tools (`medical_records.query`, `guideline.search`, `guardrails.check`, `careplan.write`, `automations.log`).
- `POST /mcp/run/{tool_name}` executes a tool; payload must match the schema.
- `GET /mcp/resources`, `GET /mcp/resources/read?uri=...` provide context resources.
- `GET /mcp/prompts`, `POST /mcp/prompts/{name}/render` expose prompt templates.
- High-risk tools require approval header: `X-MCP-Approval: approved`.

## Agentic runtime controls
- Set `AGENT_RUNTIME=openai_agents` to enable planner/act/observe/critic execution.
- Runtime controls (see `.env.example`): `AGENT_MAX_STEPS`, `AGENT_MAX_TOOL_RETRIES`,
  `AGENT_RETRY_BACKOFF_MS`, `AGENT_CHECKPOINTING`, `AGENT_ENABLE_LLM_PLANNER`,
  `AGENT_ENABLE_LLM_CRITIC`.
- Policy controls: `AGENT_DEFAULT_SCOPES`, `AGENT_AUTO_APPROVED_TOOLS`.
- `POST /chat/triage` accepts optional request fields:
  - `agent_session_id`: resume from in-memory checkpoint.
  - `agent_scopes`: override default scopes for this request.
  - `agent_approved_tools`: explicit tool approvals for this request.
- You can also send approval header `X-MCP-Approval: approved` to auto-approve
  `triage.generate` and `careplan.write` in `/chat/triage`.

## Prompt templates
- System prompt: `backend/agent/planner/prompts/system.md`
- Policy prompt: `backend/agent/planner/prompts/policy.md`
- Response prompt: `backend/agent/planner/prompts/response.md`
- Extraction prompt: `backend/agent/planner/prompts/extraction.md`

## Docker builds
- **Backend API** (`infra/docker/api.Dockerfile`): `docker build -f infra/docker/api.Dockerfile -t skinwatch-api .`
- **Frontend web** (`frontend/web/Dockerfile`): `docker build -f frontend/web/Dockerfile frontend/web -t skinwatch-web`
- `docker-compose.yml` wires API, web, multimodal stub, MinIO, and n8n.

## Next steps
1. Implement medical record resource validation + Alembic migrations.
2. Swap stub multimodal engine with actual Qwen2-VL + Whisper + Llama endpoints (vLLM/TGI).
3. Flesh out mobile/web clients using the provided API surface.
4. Expand pytest coverage for guardrails + retrieval + schema validation.
5. Configure CI and production-ready observability.
