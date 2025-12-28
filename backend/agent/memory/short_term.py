from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from loguru import logger
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.db.session import engine


def get_recent_history(patient_id: str, limit: int = 5) -> list[dict[str, Any]]:
    query = text(
        """
        SELECT user_message, assistant_reply, created_at, source
        FROM conversations
        WHERE patient_id = :patient_id
        ORDER BY created_at DESC
        LIMIT :limit
        """
    )
    try:
        with engine.begin() as conn:
            rows = conn.execute(query, {"patient_id": patient_id, "limit": limit}).mappings().all()
            return [dict(row) for row in rows]
    except SQLAlchemyError as exc:  # pragma: no cover - db dependent
        logger.warning("Failed to fetch dialog history: {}", exc)
        return []


def record_turn(
    patient_id: str,
    user_message: str,
    assistant_reply: str | dict[str, Any],
    intent: str | None = None,
    entities: dict[str, Any] | None = None,
    risk_level: str | None = None,
    source: str = "chat",
) -> None:
    reply_text = assistant_reply if isinstance(assistant_reply, str) else json.dumps(assistant_reply)
    query = text(
        """
        INSERT INTO conversations (patient_id, user_message, assistant_reply, risk_level, source, created_at)
        VALUES (:patient_id, :user_message, :assistant_reply, :risk_level, :source, :created_at)
        """
    )
    try:
        with engine.begin() as conn:
            conn.execute(
                query,
                {
                    "patient_id": patient_id,
                    "user_message": user_message,
                    "assistant_reply": reply_text,
                    "risk_level": risk_level,
                    "source": f"{source}:{intent}" if intent else source,
                    "created_at": datetime.utcnow(),
                },
            )
    except SQLAlchemyError as exc:  # pragma: no cover - db dependent
        logger.warning("Failed to record dialog turn: {}", exc)


def log_nlu_event(patient_id: str | None, raw_text: str, result: dict[str, Any], source: str = "chat") -> None:
    query = text(
        """
        INSERT INTO nlu_events (patient_id, raw_text, intent, entities, source, created_at)
        VALUES (:patient_id, :raw_text, :intent, :entities::jsonb, :source, :created_at)
        """
    )
    try:
        with engine.begin() as conn:
            conn.execute(
                query,
                {
                    "patient_id": patient_id,
                    "raw_text": raw_text,
                    "intent": result.get("intent"),
                    "entities": result.get("entities", {}),
                    "source": source,
                    "created_at": datetime.utcnow(),
                },
            )
    except SQLAlchemyError as exc:  # pragma: no cover - db dependent
        logger.warning("Failed to log NLU event: {}", exc)
