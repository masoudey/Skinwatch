from __future__ import annotations

from backend.agent.graph.state import GraphState


def route_after_guardrails(state: GraphState) -> str:
    if state.get("nlu_error"):
        return "triage"
    guardrail_result = state.get("guardrail_result")
    if guardrail_result and guardrail_result.red_flag:
        return "red_flag"
    if state.get("nlu_needs_clarification"):
        return "clarify"
    intent = state.get("nlu_intent") or "triage"
    if intent == "medication_update":
        return "medication_update"
    if intent and intent != "triage":
        return "non_triage"
    return "triage"
