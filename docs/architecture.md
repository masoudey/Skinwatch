# SkinWatch Architecture (v1.0)

## Scope
Safety-aware multimodal triage & self-care assistant for older adults. Consumes medical records history + vision + voice + text to produce personalized guidance and escalation decisions (not diagnoses).

## System Overview
- **Clients**: React Native mobile (MVP) + caregiver web (v2) with large-text, high-contrast UI.
- **Core Services** (FastAPI microservices wired via API gateway):
  - `api-gateway`: auth + orchestration (this repo).
  - `patient-profile`: Postgres JSONB medical records store + Feast/SQL features.
  - `guardrails`: deterministic YAML rule packs.
  - `retrieval`: pgvector-backed RAG over patient timeline + clinical guidelines.
  - `multimodal-engine`: VLM (Qwen2-VL) + Whisper ASR + Llama-3.1 generator behind a tool router.
  - `mlops`: adapter training, evaluation, registry.
  - `observability`: metrics/logs/safety stream (Prometheus + Grafana + ELK).
- **Data plane**: Postgres 16 (Neon connection), pgvector, MinIO/S3 for media, Feast for rolling features, optional MCP tools (`medical_records.query`, `vector.search`, `rules.check`, `careplan.write`, `notes.write`).

## Tech Stack
- Python 3.11, FastAPI, SQLAlchemy, Alembic, Pydantic.
- Postgres 16 hosted by Neon (`postgresql://neondb_owner:…`), pgvector extension, JSONB medical records payloads.
- Object store: MinIO locally, S3 in prod with presigned uploads.
- Infra: Docker/Docker Compose (local), Kubernetes (prod), GitHub Actions CI, Weights & Biases/MLflow registry.
- Deployable to Hugging Face Spaces via Docker Spacefile for demos.

## Models
- **Text LLM**: Llama-3.1-8B-Instruct (or 70B) with PEFT/LoRA adapters.
- **Medical option**: Meditron-7B or ClinicalCamel-8B when GPU limited.
- **Vision**: Qwen2-VL-7B or LLaVA-1.6-Mistral using ViT-L/14; optional CLIP+caption fallback.
- **Audio**: Whisper-small (distil-whisper for edge) for voice notes.
- **Fusion**: Late fusion prompt with structured slots + guardrail gating.

## Data & Schema
Key tables:
- `patients`, `encounters` → demographic + visit metadata.
- `medical_records_resources` → JSONB medical records payloads indexed w/ GIN.
- `media_blobs` + `media_annotations` → uploaded assets and clinician/VLM labels.
- `embeddings`, `guideline_chunks` → pgvector stores for patient timeline + curated guidelines.
- `triage_sessions` → raw multimodal request/response/guardrail logs per encounter.
- `careplans`, `rules_audit`, `safety_events` → downstream actions & safety instrumentation.
- `model_artifacts`, `training_runs`, `automation_runs` → ML + automation observability.
JSONB holds medical record types (Patient, Condition, MedicationStatement, AllergyIntolerance, Observation, Media, CarePlan, QuestionnaireResponse, DiagnosticReport). HNSW indexes exist on embedding-heavy tables; timestamps default to NOW() for lineage.

## APIs (FastAPI)
- `POST /auth/login` → JWT.
- `POST /auth/device` → device pairing token.
- `POST /media/presign`, `POST /media/commit` for uploads.
- `POST /records/{type}`, `GET /records/{type}?patient_id=...` (validated subset of medical records R4).
- `POST /chat/triage` → structured JSON (triage, reasons, advice, citations, careplan_id).
- Admin endpoints (future): `/ml/adapter/train`, `/ml/models`, `/safety/test-suite/run`.

## Guardrails
YAML packs in `backend/agent/guardrails/`. Execution order: parse inputs → red flags (hard EMERGENCY), contraindications (mutate advice) → image quality gating → language grade enforcement (Flesch-Kincaid ≤ 7). Unit-test via pytest. Logs stored in `rules_audit`.

## Retrieval & Prompting
- Patient timeline RAG: active conditions, meds, allergies, last vitals, similar encounters.
- Guideline snippets stored in `knowledge/sources/dermatology_guides/`, chunked + embedded into the `guideline_chunks` table (pgvector, cosine). Embeddings via `thenlper/gte-small`.
- Prompt template (see `backend/agent/planner/prompts/system.md`) injects patient facts, image summary, ASR text, questionnaire, rule output. JSON schema enforced post-generation.

## Model Context Protocol layer
- FastAPI exposes `/mcp/tools` + `/mcp/run/{tool}` when `ENABLE_MCP=true`.
- Tools currently implemented: `medical_records.query`, `guideline.search`, `guardrails.check`, `careplan.write`, `automations.log`.
- N8n workflows, LangChain/LangGraph agents, or MCP-compatible copilots can call these tools instead of hitting bespoke endpoints, ensuring a single source of truth for safety/rule execution.

## Training Plan (existing datasets only)
- **Text adapters**: LoRA on `StanfordAIMI/medical_meadow`, `curai/curai-consultations`, and `allenai/medmcqa` for QA style. Future: add `MuHdi/healthadvice` (public) after vetting.
- **Vision adapters**: use ISIC 2019 + Derm7pt for skin descriptors; optionally PAD-UFES for ulcers. Input -> textual descriptors to align with VLM summarizer prompt.
- **Audio summarization**: Whisper-small fine-tuned with public respiratory/triage corpora (e.g., `mozilla-foundation/common_voice_17_0`, `medical-speech/urat`).
- Monthly continual learning on de-identified, clinician-reviewed encounters that passed the safety suite; never per-patient tuning.

## Evaluation & Gating
- Automated: triage accuracy on >300 curated public cases, red-flag recall ≥0.98, unsafe reassurance ≤0.01, grounded citations ≥0.9, reading level ≤7, robustness stress (low light, noisy ASR, conflicting history).
- Human factors: SUS ≥75, Trust ≥4/5, Task success ≥85% among older adults/caregivers.
- Gating: deterministic safety suite before deployment, followed by shadow deploy and distribution checks.

## Deployment
- `docker-compose.yml` for local stack (API + stubbed multimodal-engine + MinIO, Neon Postgres via connection string).
- K8s manifests in `infra/k8s/base/` for prod scaling, hooking secrets from Vault.
- Hugging Face Space via `infra/docker/hf_space/Spacefile` pointing at repo infra/docker/api.Dockerfile for demo/public preview.
- n8n automation exports live in `automation/n8n/` and orchestrate nightly guideline ingestion, adapter training triggers, health checks, and Slack alerts while logging to `automation_runs`.

## Roadmap (12 weeks)
1. Weeks 1-2: DB schema, auth, media upload, medical records adapters.
2. Week 3: Wire Whisper + Qwen2-VL; finalize image summary prompt.
3. Week 4: Guardrails v1 w/ tests.
4. Week 5: RAG + prompt builder + schema validation.
5. Week 6: Baseline E2E + CarePlan persistence + audit logging.
6. Week 7: LoRA v1 on public datasets; gating + registry.
7. Week 8: Mobile polish, caregiver notifications, observability.
8. Week 9-10: Evaluation study prep (protocols, consent, questionnaires).
9. Week 11-12: Run study, analyze, iterate for deployment.
