from __future__ import annotations

from typing import Any

from backend.agent.graph.state import GraphState
from backend.agent.guardrails import safety_checks as guardrails


def run_guardrails(state: GraphState) -> dict[str, Any]:
    request = state["request"]
    guardrail_result = guardrails.check(
        request.symptoms_text,
        state.get("asr_text"),
        state.get("patient_facts", {}),
        state.get("image_summary") or {},
        entities=state.get("nlu_entities"),
    )
    return {"guardrail_result": guardrail_result}
