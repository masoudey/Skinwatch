CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

-- Stores de-identified patient records and preferences
-- Caregivers / family contacts
CREATE TABLE IF NOT EXISTS caregivers (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL,
    email TEXT,
    phone TEXT,
    telegram_chat_id TEXT,
    preferred_channel TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Stores de-identified patient records and preferences
CREATE TABLE IF NOT EXISTS patients (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    pseudo_id TEXT UNIQUE,
    external_id TEXT UNIQUE,
    name TEXT NOT NULL,
    age INT,
    gender TEXT,
    language TEXT DEFAULT 'en',
    conditions JSONB DEFAULT '[]'::jsonb,
    allergies JSONB DEFAULT '[]'::jsonb,
    medications JSONB DEFAULT '[]'::jsonb,
    caregiver_id UUID REFERENCES caregivers(id),
    preferred_channel TEXT,
    channel_handle TEXT,
    morning_reminder BOOLEAN DEFAULT TRUE,
    evening_reminder BOOLEAN DEFAULT FALSE,
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    prefs_jsonb JSONB DEFAULT '{}'::jsonb
);

-- Encounter metadata tracking modality/channel per patient
CREATE TABLE IF NOT EXISTS encounters (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_id UUID REFERENCES patients(id),
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    encounter_type TEXT,
    channel TEXT
);

-- Canonical Medical records bundles stored as JSONB
CREATE TABLE IF NOT EXISTS medical_records_resources (
    id TEXT PRIMARY KEY,
    patient_id UUID REFERENCES patients(id),
    resource_type TEXT NOT NULL,
    resource_jsonb JSONB NOT NULL,
    indexed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Hybrid Medical records tables with typed columns + full payload for fast filters
CREATE TABLE IF NOT EXISTS medical_records_conditions (
    id TEXT PRIMARY KEY,
    patient_id UUID REFERENCES patients(id),
    encounter_id TEXT,
    code TEXT,
    display TEXT,
    clinical_status TEXT,
    verification_status TEXT,
    category TEXT,
    onset_at TIMESTAMPTZ,
    recorded_at TIMESTAMPTZ,
    resource_jsonb JSONB NOT NULL,
    indexed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_medical_records_conditions_patient ON medical_records_conditions (patient_id, onset_at DESC);
CREATE INDEX IF NOT EXISTS idx_medical_records_conditions_code ON medical_records_conditions (code);

CREATE TABLE IF NOT EXISTS medical_records_medication_statements (
    id TEXT PRIMARY KEY,
    patient_id UUID REFERENCES patients(id),
    encounter_id TEXT,
    code TEXT,
    display TEXT,
    status TEXT,
    category TEXT,
    effective_at TIMESTAMPTZ,
    recorded_at TIMESTAMPTZ,
    resource_jsonb JSONB NOT NULL,
    indexed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_medical_records_med_patient ON medical_records_medication_statements (patient_id, effective_at DESC);
CREATE INDEX IF NOT EXISTS idx_medical_records_med_code ON medical_records_medication_statements (code);

CREATE TABLE IF NOT EXISTS medical_records_observations (
    id TEXT PRIMARY KEY,
    patient_id UUID REFERENCES patients(id),
    encounter_id TEXT,
    code TEXT,
    display TEXT,
    status TEXT,
    category TEXT,
    effective_at TIMESTAMPTZ,
    issued_at TIMESTAMPTZ,
    value TEXT,
    resource_jsonb JSONB NOT NULL,
    indexed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_medical_records_obs_patient ON medical_records_observations (patient_id, effective_at DESC);
CREATE INDEX IF NOT EXISTS idx_medical_records_obs_code ON medical_records_observations (code);

CREATE TABLE IF NOT EXISTS medical_records_allergy_intolerances (
    id TEXT PRIMARY KEY,
    patient_id UUID REFERENCES patients(id),
    encounter_id TEXT,
    code TEXT,
    display TEXT,
    clinical_status TEXT,
    verification_status TEXT,
    category TEXT,
    recorded_at TIMESTAMPTZ,
    resource_jsonb JSONB NOT NULL,
    indexed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_medical_records_allergy_patient ON medical_records_allergy_intolerances (patient_id, recorded_at DESC);
CREATE INDEX IF NOT EXISTS idx_medical_records_allergy_code ON medical_records_allergy_intolerances (code);

-- Uploaded photo/audio/document metadata
CREATE TABLE IF NOT EXISTS media_blobs (
    id TEXT PRIMARY KEY,
    patient_id UUID REFERENCES patients(id),
    kind TEXT,
    s3_uri TEXT NOT NULL,
    sha256 TEXT,
    meta_jsonb JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- General-purpose embedding store (patient timeline, questionnaire, etc.)
CREATE TABLE IF NOT EXISTS embeddings (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_id UUID REFERENCES patients(id),
    scope TEXT NOT NULL,
    object_id TEXT NOT NULL,
    vector VECTOR(384)
);

CREATE INDEX IF NOT EXISTS idx_embeddings_vector ON embeddings USING hnsw (vector vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_medical_records_resource_jsonb ON medical_records_resources USING GIN (resource_jsonb);

-- Guideline snippets embedded for RAG similarity search
CREATE TABLE IF NOT EXISTS guideline_chunks (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    condition TEXT,
    severity TEXT,
    chunk_index INT NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_guideline_chunks_vector ON guideline_chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS careplans (
    id TEXT PRIMARY KEY,
    patient_id UUID REFERENCES patients(id),
    encounter_id UUID,
    plan_jsonb JSONB NOT NULL,
    status TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Detailed log of every guardrail hit per encounter
CREATE TABLE IF NOT EXISTS rules_audit (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    encounter_id UUID,
    rule_id TEXT,
    outcome TEXT,
    details_jsonb JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Manual or automated patient safety escalations
CREATE TABLE IF NOT EXISTS safety_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    encounter_id UUID,
    code TEXT,
    severity TEXT,
    details_jsonb JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Natural-language chat history between patients and assistant
CREATE TABLE IF NOT EXISTS conversations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_id UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    user_message TEXT NOT NULL,
    assistant_reply TEXT,
    risk_level TEXT,
    mood_score INT,
    language TEXT,
    source TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_conversations_patient_time ON conversations (patient_id, created_at DESC);

-- Reminder delivery + acknowledgement tracking
CREATE TABLE IF NOT EXISTS reminders (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_id UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    sent_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    type TEXT NOT NULL,
    status TEXT DEFAULT 'sent',
    metadata JSONB
);
CREATE INDEX IF NOT EXISTS idx_reminders_patient_time ON reminders (patient_id, sent_at DESC);

-- Alerts routed to caregivers or clinical staff
CREATE TABLE IF NOT EXISTS alerts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_id UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    caregiver_id UUID REFERENCES caregivers(id),
    trigger_type TEXT NOT NULL,
    risk_level TEXT,
    summary TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved BOOLEAN DEFAULT FALSE,
    resolved_at TIMESTAMPTZ,
    resolution_note TEXT
);
CREATE INDEX IF NOT EXISTS idx_alerts_patient_time ON alerts (patient_id, created_at DESC);

-- Raw triage conversations (request, multimodal summaries, final response)
CREATE TABLE IF NOT EXISTS triage_sessions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_id UUID REFERENCES patients(id),
    encounter_id UUID REFERENCES encounters(id),
    request_jsonb JSONB NOT NULL,
    response_jsonb JSONB NOT NULL,
    guardrails_jsonb JSONB DEFAULT '[]'::jsonb,
    nlu_jsonb JSONB DEFAULT '{}'::jsonb,
    llm_model TEXT,
    vlm_model TEXT,
    asr_model TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_triage_sessions_patient ON triage_sessions (patient_id, created_at DESC);

-- NLU audit trail
CREATE TABLE IF NOT EXISTS nlu_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_id UUID,
    raw_text TEXT NOT NULL,
    intent TEXT,
    entities JSONB,
    source TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_nlu_events_patient_time ON nlu_events (patient_id, created_at DESC);

-- Clinician or model annotations over uploaded media for QA
CREATE TABLE IF NOT EXISTS media_annotations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    media_id TEXT REFERENCES media_blobs(id),
    annotator TEXT,
    labels_jsonb JSONB DEFAULT '[]'::jsonb,
    quality_jsonb JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Registry of adapter/model artifacts produced by training
CREATE TABLE IF NOT EXISTS model_artifacts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL,
    modality TEXT NOT NULL,
    version TEXT NOT NULL,
    storage_uri TEXT NOT NULL,
    metrics_jsonb JSONB DEFAULT '{}'::jsonb,
    metadata_jsonb JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Training job tracking for LoRA/Fusion/ASR fine-tunes
CREATE TABLE IF NOT EXISTS training_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    artifact_id UUID REFERENCES model_artifacts(id),
    dataset_id TEXT,
    params_jsonb JSONB DEFAULT '{}'::jsonb,
    status TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ
);

-- Automation workflow executions (powered by n8n)
CREATE TABLE IF NOT EXISTS automation_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    workflow_name TEXT NOT NULL,
    run_id TEXT,
    payload_jsonb JSONB DEFAULT '{}'::jsonb,
    status TEXT,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ,
    error TEXT
);
