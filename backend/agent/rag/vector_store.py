from __future__ import annotations

from typing import Protocol

from backend.agent.rag.types import Passage


class VectorStore(Protocol):
    def similarity_search(
        self,
        query_embedding: list[float],
        k: int,
        filters: dict[str, object] | None = None,
    ) -> list[Passage]:
        ...
