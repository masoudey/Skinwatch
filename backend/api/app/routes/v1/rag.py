from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends

from backend.api.app.settings import get_settings
from backend.api.app.deps import User, get_current_user
from backend.api.app.schemas.patient import RAGRequest, RAGResponse
from backend.agent.rag import retriever as retrieval

router = APIRouter(prefix="/rag", tags=["rag"], dependencies=[Depends(get_current_user)])
settings = get_settings()


@router.post("/search", response_model=RAGResponse)
async def rag_search(payload: RAGRequest, _: User = Depends(get_current_user)) -> RAGResponse:
    hits = await asyncio.to_thread(retrieval.search_guidelines, payload.query, payload.limit)
    snippets = [hit.content for hit in hits]
    metadata = [
        {
            "id": hit.id,
            "title": hit.title,
            "source": hit.source,
            "score": hit.score,
            "condition": hit.condition,
            "severity": hit.severity,
        }
        for hit in hits
    ]
    return RAGResponse(snippets=snippets, metadata=metadata)


@router.post("/ask")
async def rag_ask(payload: RAGRequest, _: User = Depends(get_current_user)):
    """RAG context for LLM generation or optional LangChain QA."""
    if settings.rag_backend.lower().strip() == "langchain_qa":
        return await asyncio.to_thread(retrieval.answer_with_langchain_qa, payload.query)
    result = await asyncio.to_thread(retrieval.build_retrieval_context, payload.query)
    return result
