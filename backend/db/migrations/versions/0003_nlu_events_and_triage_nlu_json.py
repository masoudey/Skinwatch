"""Add NLU events table and triage_sessions.nlu_jsonb."""

from __future__ import annotations

from alembic import op

# revision identifiers, used by Alembic.
revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE triage_sessions ADD COLUMN IF NOT EXISTS nlu_jsonb JSONB DEFAULT '{}'::jsonb;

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
        """
    )


def downgrade() -> None:
    # Non-destructive downgrade to preserve audit trail.
    pass
