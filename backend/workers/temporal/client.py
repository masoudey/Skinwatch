from __future__ import annotations

from datetime import timedelta
from uuid import uuid4

from backend.api.app.settings import get_settings


async def start_notify_followup_workflow(payload: dict) -> dict[str, str]:
    settings = get_settings()
    if not settings.temporal_enabled:
        raise RuntimeError("Temporal workflows are disabled (TEMPORAL_ENABLED=false)")

    try:
        from temporalio.client import Client
    except Exception as exc:  # pragma: no cover - dependency optional
        raise RuntimeError("temporalio is not installed") from exc

    from backend.workers.temporal.workflows import NotifyFollowupEscalationWorkflow

    client = await Client.connect(
        settings.temporal_target_host,
        namespace=settings.temporal_namespace,
    )
    workflow_id = (
        f"{settings.temporal_workflow_prefix}-"
        f"{payload.get('patient_id') or payload.get('user_id') or 'unknown'}-"
        f"{uuid4().hex[:8]}"
    )
    handle = await client.start_workflow(
        NotifyFollowupEscalationWorkflow.run,
        payload,
        id=workflow_id,
        task_queue=settings.temporal_task_queue,
        execution_timeout=timedelta(hours=24),
    )
    return {
        "workflow_id": handle.id,
        "run_id": handle.first_execution_run_id,
        "task_queue": settings.temporal_task_queue,
    }
