from __future__ import annotations

from typing import Any, Optional

from backend.agent.rag.retriever import RAGRetriever
from backend.agent.rag.types import Passage

try:  # optional dependency
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever
except Exception:  # pragma: no cover - optional
    Document = None

    class BaseRetriever:  # type: ignore[no-redef]
        pass


class CoreRAGAsLangChainRetriever(BaseRetriever):
    """
    Thin adapter: LangChain calls _get_relevant_documents(query)
    and we delegate to the core RAGRetriever.
    """

    def __init__(self, core: RAGRetriever, default_filters: Optional[dict[str, Any]] = None):
        super().__init__()
        self.core = core
        self.default_filters = default_filters

    def _passage_to_doc(self, p: Passage):
        if Document is None:
            raise RuntimeError("LangChain is not available")
        return Document(
            page_content=p.text,
            metadata={
                "id": p.id,
                "source": p.source,
                "url": p.url,
                "score": p.score,
                **(p.metadata or {}),
            },
        )

    def _get_relevant_documents(self, query: str, *, run_manager=None):
        passages = self.core.retrieve(query=query, filters=self.default_filters)
        return [self._passage_to_doc(p) for p in passages]
