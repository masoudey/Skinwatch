"""Add hybrid medical records tables with typed columns and JSONB payloads."""

from __future__ import annotations

from alembic import op

# revision identifiers, used by Alembic.
revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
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
        """
    )


def downgrade() -> None:
    # No destructive downgrade to avoid data loss.
    pass
