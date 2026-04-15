from __future__ import annotations

from typing import Any, NotRequired, TypedDict

from backend.agent.guardrails import safety_checks as guardrails
from backend.api.app.schemas.triage import TriageRequest


class GraphState(TypedDict):
    request: TriageRequest
    agent_session_id: NotRequired[str]
    agent_trace: NotRequired[dict[str, Any]]
    image_url: NotRequired[str]
    audio_url: NotRequired[str]
    image_summary: NotRequired[dict[str, Any]]
    asr_text: NotRequired[str | None]
    combined_text: NotRequired[str]
    nlu_result: NotRequired[dict[str, Any]]
    nlu_intent: NotRequired[str]
    nlu_entities: NotRequired[dict[str, Any]]
    nlu_confidence: NotRequired[float | None]
    nlu_needs_clarification: NotRequired[bool]
    nlu_error: NotRequired[bool]
    patient_facts: NotRequired[dict[str, Any]]
    guardrail_result: NotRequired[guardrails.GuardrailResult]
    dialog_history: NotRequired[list[dict[str, Any]]]
    context: NotRequired[dict[str, Any]]
    response: NotRequired[dict[str, Any]]
    careplan_id: NotRequired[str]
    skip_careplan_persist: NotRequired[bool]
