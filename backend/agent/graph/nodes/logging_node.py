from __future__ import annotations

import asyncio
from typing import Any

from backend.agent.graph.state import GraphState
from backend.agent.memory import short_term as dialog
from backend.agent.tools import routine_tools as careplan
from backend.db.repository import audit


def _attach_guardrails(response: dict[str, Any], guardrail_result) -> None:
    if not guardrail_result:
        return
    response.setdefault("guardrails", [])
    response["guardrails"].extend(
        {
            "rule_id": hit.rule_id,
            "outcome": hit.outcome,
            "message": hit.message,
            "triage": hit.triage,
        }
        for hit in guardrail_result.hits
    )


async def persist(state: GraphState) -> dict[str, Any]:
    request = state["request"]
    response = state.get("response") or {}
    guardrail_result = state.get("guardrail_result")
    careplan_id = response.get("careplan_id")
    if not careplan_id and not state.get("skip_careplan_persist"):
        careplan_id = await asyncio.to_thread(careplan.write, request.patient_id, response)
    if careplan_id:
        response["careplan_id"] = careplan_id
    _attach_guardrails(response, guardrail_result)
    await asyncio.to_thread(audit.save, request, response, guardrail_result, state.get("nlu_result"))
    combined_text = state.get("combined_text") or request.symptoms_text or ""
    await asyncio.to_thread(
        dialog.record_turn,
        request.patient_id,
        combined_text,
        response,
        intent=state.get("nlu_intent"),
        entities=state.get("nlu_entities"),
        risk_level=response.get("triage"),
    )
    return {"response": response, "careplan_id": careplan_id}
