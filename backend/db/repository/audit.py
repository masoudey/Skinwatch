from datetime import datetime
from typing import Any

from loguru import logger
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.db.session import engine


def save(request: Any, response: dict[str, Any], guardrail_result: Any, nlu_result: dict[str, Any] | None = None) -> None:
    query = text(
        """
        INSERT INTO rules_audit (id, encounter_id, rule_id, outcome, details_jsonb, created_at)
        VALUES (gen_random_uuid(), :encounter_id, :rule_id, :outcome, :details::jsonb, :created_at)
        """
    )
    details = {
        "request": request.model_dump() if hasattr(request, "model_dump") else str(request),
        "response": response,
        "guardrails": getattr(guardrail_result, "hits", []),
        "nlu": nlu_result or {},
    }
    try:
        with engine.begin() as conn:
            for hit in guardrail_result.hits:
                conn.execute(
                    query,
                    {
                        "encounter_id": request.patient_id,
                        "rule_id": hit.rule_id,
                        "outcome": hit.outcome,
                        "details": details,
                        "created_at": datetime.utcnow(),
                    },
                )
    except SQLAlchemyError as exc:  # pragma: no cover - db dependent
        logger.warning("Audit write failed: {}", exc)
