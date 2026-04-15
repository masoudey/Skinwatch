from __future__ import annotations

from datetime import datetime
from typing import Any

import httpx
from loguru import logger
from sqlalchemy import text

from backend.api.app.settings import get_settings
from backend.db.repository import automation as automation_repo
from backend.db.session import engine


async def dispatch_notification(payload: dict[str, Any]) -> dict[str, Any]:
    channel = str(payload.get("channel") or "").strip().lower()
    handle = str(payload.get("handle") or "").strip()
    message = str(payload.get("text") or "").strip()
    if channel not in {"telegram", "whatsapp", "web"}:
        raise ValueError(f"Unsupported channel: {channel}")
    if not handle:
        raise ValueError("handle is required")
    if not message:
        raise ValueError("text is required")

    settings = get_settings()
    logger.info("Temporal notify dispatch via {} to {}", channel, handle)
    if settings.n8n_webhook_url:
        body = {
            "user_id": payload.get("user_id") or payload.get("patient_id") or handle,
            "channel": channel,
            "text": message,
        }
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(settings.n8n_webhook_url, json=body)
            resp.raise_for_status()

    automation_repo.log_run(
        workflow_name="temporal.notify",
        status="sent",
        payload={"channel": channel, "handle": handle},
    )
    return {"status": "queued", "channel": channel, "handle": handle}


async def schedule_followup(payload: dict[str, Any]) -> dict[str, Any]:
    followup_message = str(payload.get("followup_text") or "").strip()
    patient_id = payload.get("patient_id")
    if not patient_id:
        raise ValueError("patient_id is required for follow-up")
    if not followup_message:
        followup_message = "How are your symptoms now compared with earlier?"

    automation_repo.log_run(
        workflow_name="temporal.followup",
        status="scheduled",
        payload={
            "patient_id": patient_id,
            "followup_text": followup_message,
        },
    )
    return {"status": "scheduled", "patient_id": patient_id, "followup_text": followup_message}


async def create_escalation(payload: dict[str, Any]) -> dict[str, Any]:
    patient_id = payload.get("patient_id")
    if not patient_id:
        raise ValueError("patient_id is required for escalation")

    severity = str(payload.get("escalation_severity") or "urgent").lower()
    reason = str(payload.get("escalation_reason") or "workflow escalation").strip()
    event_id: str | None = None
    query = text(
        """
        INSERT INTO safety_events (id, encounter_id, code, severity, details_jsonb, created_at)
        VALUES (gen_random_uuid(), NULL, :code, :severity, :details::jsonb, :created_at)
        RETURNING id::text
        """
    )
    with engine.begin() as conn:
        event_id = conn.execute(
            query,
            {
                "code": "temporal_escalation",
                "severity": severity,
                "details": {"patient_id": patient_id, "reason": reason},
                "created_at": datetime.utcnow(),
            },
        ).scalar()

    automation_repo.log_run(
        workflow_name="temporal.escalation",
        status="created",
        payload={"patient_id": patient_id, "event_id": event_id, "severity": severity},
    )
    return {
        "status": "created",
        "patient_id": patient_id,
        "event_id": event_id,
        "severity": severity,
        "reason": reason,
    }
