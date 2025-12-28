from __future__ import annotations

import asyncio
from typing import Any

from backend.agent.graph.state import GraphState
from backend.agent.rag import retriever as retrieval


async def build_context(state: GraphState) -> dict[str, Any]:
    request = state["request"]
    context = await asyncio.to_thread(
        retrieval.build_context,
        state.get("patient_facts", {}),
        request,
        state.get("image_summary") or {},
        state.get("asr_text"),
        state.get("nlu_result"),
    )
    dialog_history = state.get("dialog_history") or []
    context["dialog_history"] = dialog_history
    return {"context": context}
