from __future__ import annotations

from functools import lru_cache
from typing import Any

from backend.agent.graph import build_graph
from backend.api.app.schemas.triage import TriageRequest
from backend.observability.langsmith import build_langsmith_config


@lru_cache(maxsize=1)
def _get_graph():
    return build_graph()


class LangGraphRuntime:
    async def run(self, request: TriageRequest) -> dict[str, Any]:
        graph = _get_graph()
        config = build_langsmith_config()
        if config:
            state = await graph.ainvoke({"request": request}, config=config)
        else:
            state = await graph.ainvoke({"request": request})
        return state.get("response", {})
