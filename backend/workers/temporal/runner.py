from __future__ import annotations

import asyncio

from loguru import logger

from backend.api.app.settings import get_settings
from backend.workers.temporal.activities import (
    create_escalation,
    dispatch_notification,
    schedule_followup,
)
from backend.workers.temporal.workflows import NotifyFollowupEscalationWorkflow


async def run_worker() -> None:
    settings = get_settings()
    if not settings.temporal_enabled:
        logger.info("TEMPORAL_ENABLED=false; temporal worker will not start")
        return

    try:
        from temporalio.client import Client
        from temporalio.worker import Worker
    except Exception as exc:  # pragma: no cover - dependency optional
        raise RuntimeError("temporalio is not installed") from exc

    client = await Client.connect(
        settings.temporal_target_host,
        namespace=settings.temporal_namespace,
    )
    worker = Worker(
        client,
        task_queue=settings.temporal_task_queue,
        workflows=[NotifyFollowupEscalationWorkflow],
        activities=[dispatch_notification, schedule_followup, create_escalation],
    )
    logger.info(
        "Temporal worker started on {} queue {}",
        settings.temporal_target_host,
        settings.temporal_task_queue,
    )
    await worker.run()


def main() -> None:
    asyncio.run(run_worker())


if __name__ == "__main__":
    main()
