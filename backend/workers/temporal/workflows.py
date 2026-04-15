from __future__ import annotations

from datetime import timedelta
from typing import Any

from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    from backend.workers.temporal import activities


@workflow.defn
class NotifyFollowupEscalationWorkflow:
    @workflow.run
    async def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        result["notification"] = await workflow.execute_activity(
            activities.dispatch_notification,
            payload,
            start_to_close_timeout=timedelta(minutes=2),
        )

        followup_after_minutes = int(payload.get("followup_after_minutes") or 0)
        if followup_after_minutes > 0:
            await workflow.sleep(timedelta(minutes=followup_after_minutes))
            result["followup"] = await workflow.execute_activity(
                activities.schedule_followup,
                payload,
                start_to_close_timeout=timedelta(minutes=2),
            )

        if bool(payload.get("escalate")):
            result["escalation"] = await workflow.execute_activity(
                activities.create_escalation,
                payload,
                start_to_close_timeout=timedelta(minutes=2),
            )

        return result
