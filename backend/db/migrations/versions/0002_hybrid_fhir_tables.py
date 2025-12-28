"""Add hybrid FHIR tables with typed columns and JSONB payloads."""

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
        CREATE TABLE IF NOT EXISTS fhir_conditions (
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
        CREATE INDEX IF NOT EXISTS idx_fhir_conditions_patient ON fhir_conditions (patient_id, onset_at DESC);
        CREATE INDEX IF NOT EXISTS idx_fhir_conditions_code ON fhir_conditions (code);

        CREATE TABLE IF NOT EXISTS fhir_medication_statements (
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
        CREATE INDEX IF NOT EXISTS idx_fhir_med_patient ON fhir_medication_statements (patient_id, effective_at DESC);
        CREATE INDEX IF NOT EXISTS idx_fhir_med_code ON fhir_medication_statements (code);

        CREATE TABLE IF NOT EXISTS fhir_observations (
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
        CREATE INDEX IF NOT EXISTS idx_fhir_obs_patient ON fhir_observations (patient_id, effective_at DESC);
        CREATE INDEX IF NOT EXISTS idx_fhir_obs_code ON fhir_observations (code);

        CREATE TABLE IF NOT EXISTS fhir_allergy_intolerances (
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
        CREATE INDEX IF NOT EXISTS idx_fhir_allergy_patient ON fhir_allergy_intolerances (patient_id, recorded_at DESC);
        CREATE INDEX IF NOT EXISTS idx_fhir_allergy_code ON fhir_allergy_intolerances (code);
        """
    )


def downgrade() -> None:
    # No destructive downgrade to avoid data loss.
    pass
