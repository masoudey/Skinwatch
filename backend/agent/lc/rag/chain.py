from __future__ import annotations

from typing import List


def _docs_to_context(docs: List[object]) -> str:
    chunks = []
    for i, doc in enumerate(docs, start=1):
        meta = getattr(doc, "metadata", {}) or {}
        src = meta.get("source", "unknown")
        url = meta.get("url")
        header = f"[{i}] {src}" + (f" ({url})" if url else "")
        chunks.append(header + "\n" + getattr(doc, "page_content", ""))
    return "\n\n".join(chunks)


def build_rag_chain(llm, retriever):
    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.runnables import RunnableLambda, RunnablePassthrough
    except Exception as exc:  # pragma: no cover - optional
        raise RuntimeError("LangChain is not available") from exc

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a cautious skincare medical assistant. "
                "Do not diagnose. Use the provided sources. "
                "If sources are insufficient, say so and ask a follow-up question.",
            ),
            (
                "human",
                "Question:\n{question}\n\nSources:\n{context}\n\n"
                "Write a helpful answer and include inline citations like [1], [2].",
            ),
        ]
    )

    chain = (
        {
            "question": RunnablePassthrough(),
            "docs": retriever,
        }
        | RunnableLambda(lambda x: {"question": x["question"], "context": _docs_to_context(x["docs"])})
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain
