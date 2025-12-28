from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import text

from backend.db.session import engine


def log_run(workflow_name: str, status: str, payload: dict[str, Any] | None = None, error: str | None = None) -> str:
    run_id = f"mcp_{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}"
    query = text(
        """
        INSERT INTO automation_runs (id, workflow_name, status, payload_jsonb, started_at, finished_at, error)
        VALUES (:id, :workflow_name, :status, :payload::jsonb, :started_at, :finished_at, :error)
        """
    )
    with engine.begin() as conn:
        conn.execute(
            query,
            {
                "id": run_id,
                "workflow_name": workflow_name,
                "status": status,
                "payload": payload or {},
                "started_at": datetime.utcnow(),
                "finished_at": datetime.utcnow(),
                "error": error,
            },
        )
    return run_id
