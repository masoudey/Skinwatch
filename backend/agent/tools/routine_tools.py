import uuid
from datetime import datetime
from typing import Any

from loguru import logger
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.db.session import engine


def write(patient_id: str, response: dict[str, Any]) -> str:
    plan_id = response.get("careplan", {}).get("id") or f"cp_{uuid.uuid4().hex[:10]}"
    query = text(
        """
        INSERT INTO careplans (id, patient_id, plan_jsonb, status, created_at)
        VALUES (:id, :patient_id, :plan_jsonb::jsonb, :status, :created_at)
        ON CONFLICT (id) DO UPDATE SET plan_jsonb = EXCLUDED.plan_jsonb, status = EXCLUDED.status
        """
    )
    params = {
        "id": plan_id,
        "patient_id": patient_id,
        "plan_jsonb": response.get("careplan", {}),
        "status": response.get("careplan", {}).get("status", "draft"),
        "created_at": datetime.utcnow(),
    }
    try:
        with engine.begin() as conn:
            conn.execute(query, params)
    except SQLAlchemyError as exc:  # pragma: no cover - external DB
        logger.warning("CarePlan write failed: {}", exc)
    return plan_id
