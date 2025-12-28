from __future__ import annotations

import asyncio
from typing import Any

from loguru import logger

from backend.agent.graph.state import GraphState
from backend.agent.nlu import get_nlu_engine


async def run_nlu(state: GraphState) -> dict[str, Any]:
    request = state["request"]
    combined_text = state.get("combined_text") or request.symptoms_text or ""
    engine = get_nlu_engine()
    try:
        nlu_result = await asyncio.to_thread(engine.parse, combined_text)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("NLU parse failed: {}", exc)
        return {
            "nlu_result": {"intent": "triage", "entities": {}},
            "nlu_intent": "triage",
            "nlu_entities": {},
            "nlu_confidence": None,
            "nlu_needs_clarification": False,
            "nlu_error": True,
        }

    if combined_text:
        await asyncio.to_thread(engine.log, request.patient_id, combined_text, nlu_result, "chat")
    return {
        "nlu_result": nlu_result.to_dict(),
        "nlu_intent": nlu_result.intent,
        "nlu_entities": nlu_result.entities,
        "nlu_confidence": nlu_result.intent_confidence,
        "nlu_needs_clarification": nlu_result.needs_clarification,
        "nlu_error": False,
    }
