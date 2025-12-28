from __future__ import annotations

from typing import Any

from backend.agent.graph.state import GraphState
from backend.agent.guardrails import safety_checks as guardrails


def postprocess(state: GraphState) -> dict[str, Any]:
    response = guardrails.normalize_response(state.get("response") or {})
    response = guardrails.post_validate(response, state.get("patient_facts", {}))
    return {"response": response}
