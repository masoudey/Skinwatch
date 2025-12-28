from __future__ import annotations

import asyncio
from typing import Any

from backend.agent.graph.state import GraphState
from backend.agent.memory import short_term as dialog
from backend.agent.rag import retriever as retrieval


async def load_memory(state: GraphState) -> dict[str, Any]:
    request = state["request"]
    facts = await asyncio.to_thread(retrieval.fetch_patient_facts, request.patient_id)
    history = await asyncio.to_thread(dialog.get_recent_history, request.patient_id, 5)
    return {"patient_facts": facts, "dialog_history": history}
