"""Initial schema aligned with backend/db/init.sql."""

from __future__ import annotations

from pathlib import Path

from alembic import op

# revision identifiers, used by Alembic.
revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    schema_path = Path(__file__).resolve().parents[2] / "db" / "schema.sql"
    op.execute(schema_path.read_text())


def downgrade() -> None:
    # Downgrade is intentionally a no-op to avoid destructive drops.
    pass
