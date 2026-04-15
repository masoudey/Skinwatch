from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from loguru import logger
from rapidfuzz import process
from sentence_transformers import SentenceTransformer
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from backend.db.models.tables import guideline_chunks
from backend.api.app.settings import get_settings
from backend.db.session import engine
from backend.api.app.schemas.triage import TriageRequest
from backend.db.repository import records_store
from backend.agent.rag.embedder import Embedder
from backend.agent.rag.types import Passage
from backend.agent.rag.vector_store import VectorStore

try:  # optional langchain stack
    from langchain_postgres import PGVector as LangChainPGVector
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.llms import LlamaCpp
    from langchain.chains import RetrievalQA

    LANGCHAIN_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    LangChainPGVector = None
    HuggingFaceEmbeddings = None
    LlamaCpp = None
    RetrievalQA = None
    LANGCHAIN_AVAILABLE = False

GUIDELINE_DIR = Path(__file__).resolve().parents[3] / "knowledge" / "sources" / "dermatology_guides"
SEVERITY_HINTS = {"mild", "moderate", "severe", "urgent", "emergency", "low", "medium", "high"}
DERM_ROOT = "dermatology"


def _severity_from_token(token: str) -> str | None:
    stem = Path(token).stem.lower()
    for hint in SEVERITY_HINTS:
        if hint in stem:
            return hint
    return None


def _normalize_label(value: str | None) -> str | None:
    if not value:
        return None
    return value.replace("_", " ").replace("-", " ").lower()


def _extract_path_metadata(path: Path) -> dict[str, str | None]:
    rel = path.relative_to(GUIDELINE_DIR)
    parts = [p.lower() for p in rel.parts]
    condition = None
    severity = None

    if DERM_ROOT in parts:
        idx = parts.index(DERM_ROOT)
        if idx + 1 < len(rel.parts):
            condition = rel.parts[idx + 1]
        if idx + 2 < len(rel.parts):
            severity = _severity_from_token(rel.parts[idx + 2])

    if severity is None:
        severity = _severity_from_token(path.stem)
    if severity is None and len(rel.parts) >= 2:
        severity = _severity_from_token(rel.parts[-2])

    return {
        "source": str(rel),
        "title": path.stem.replace("_", " ").title(),
        "condition": _normalize_label(condition),
        "severity": severity,
    }


LOCAL_GUIDELINES: dict[str, dict[str, Any]] = {}
for path in GUIDELINE_DIR.rglob("*.md"):
    if path.name.lower() == "readme.md":
        continue
    meta = _extract_path_metadata(path)
    LOCAL_GUIDELINES[meta["source"]] = {
        "content": path.read_text(encoding="utf-8"),
        "meta": meta,
    }

settings = get_settings()


@dataclass
class GuidelineHit:
    id: str
    title: str
    source: str
    content: str
    score: float
    condition: str | None = None
    severity: str | None = None


@lru_cache(maxsize=1)
def _pg_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(settings.embedding_model)


def _pg_embed(text: str) -> list[float]:
    safe_text = text.strip() or "clinical triage"
    model = _pg_embedding_model()
    embedding = model.encode(safe_text, normalize_embeddings=True)
    return embedding.tolist()


def _query_pgvector_store(query_text: str, limit: int) -> list[GuidelineHit]:
    vector = _pg_embed(query_text)
    distance = guideline_chunks.c.embedding.cosine_distance(vector)
    stmt = (
        select(
            guideline_chunks.c.id,
            guideline_chunks.c.title,
            guideline_chunks.c.source,
            guideline_chunks.c.condition,
            guideline_chunks.c.severity,
            guideline_chunks.c.content,
            (1 - distance).label("score"),
        )
        .order_by(distance)
        .limit(limit)
    )
    try:
        with engine.begin() as conn:
            rows = conn.execute(stmt).all()
    except SQLAlchemyError as exc:  # pragma: no cover - external DB
        logger.warning("pgvector guideline query failed: {}", exc)
        return []

    return [
        GuidelineHit(
            id=row.id,
            title=row.title,
            source=row.source,
            content=row.content,
            score=float(row.score or 0.0),
            condition=row.condition,
            severity=row.severity,
        )
        for row in rows
    ]


def _fallback_guidelines(query_text: str, limit: int) -> list[GuidelineHit]:
    fallback_corpus = {slug: item["content"] for slug, item in LOCAL_GUIDELINES.items()}
    matches = process.extract(query_text, fallback_corpus, limit=limit)
    hits: list[GuidelineHit] = []
    for _, score, slug in matches:
        item = LOCAL_GUIDELINES[slug]
        meta = item["meta"]
        hits.append(
            GuidelineHit(
                id=f"local:{slug}",
                title=meta.get("title") or slug.replace("_", " ").title(),
                source=meta.get("source") or slug,
                content=item["content"],
                score=float(score) / 100.0,
                condition=meta.get("condition"),
                severity=meta.get("severity"),
            )
        )
    return hits


@lru_cache(maxsize=1)
def _langchain_store():
    if not LANGCHAIN_AVAILABLE:
        return None
    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    return LangChainPGVector(
        embeddings=embeddings,
        connection=settings.database_url,
        collection_name=settings.langchain_collection,
    )


def _query_langchain_store(query_text: str, limit: int) -> list[GuidelineHit]:
    if not LANGCHAIN_AVAILABLE:
        logger.warning("LangChain dependencies not installed; skipping LangChain retrieval")
        return []

    store = _langchain_store()
    if store is None:
        return []

    try:
        results = store.similarity_search_with_score(query_text, k=limit)
    except Exception as exc:  # pragma: no cover - optional backend
        logger.warning("LangChain PGVector query failed: {}", exc)
        return []

    hits: list[GuidelineHit] = []
    for idx, (doc, score) in enumerate(results, 1):
        meta = doc.metadata or {}
        hits.append(
            GuidelineHit(
                id=str(meta.get("id") or meta.get("chunk_id") or f"lc:{idx}"),
                title=str(meta.get("title") or "LangChain Guideline"),
                source=str(meta.get("source") or meta.get("path") or "langchain"),
                content=doc.page_content,
                score=float(score) if score is not None else 0.0,
                condition=meta.get("condition"),
                severity=meta.get("severity"),
            )
        )
    return hits


@lru_cache(maxsize=1)
def _langchain_llm():
    if not LANGCHAIN_AVAILABLE:
        return None
    if not settings.langchain_llamacpp_model_path:
        return None
    return LlamaCpp(
        model_path=settings.langchain_llamacpp_model_path,
        n_ctx=settings.langchain_llamacpp_n_ctx,
        n_gpu_layers=settings.langchain_llamacpp_n_gpu_layers,
        temperature=0.2,
        verbose=False,
    )


def _merge_hits(primary: list[GuidelineHit], secondary: list[GuidelineHit], limit: int) -> list[GuidelineHit]:
    seen = {hit.id for hit in primary}
    merged = list(primary)
    for hit in secondary:
        if hit.id in seen:
            continue
        merged.append(hit)
        seen.add(hit.id)
        if len(merged) >= limit:
            break
    return merged[:limit]


def search_guidelines(query_text: str, limit: int = 3) -> list[GuidelineHit]:
    backend = settings.rag_backend.lower().strip()

    if backend in {"langchain", "langchain_qa"}:
        hits = _query_langchain_store(query_text, limit)
        if hits:
            return hits
        logger.info("LangChain RAG empty; falling back to pgvector")
        hits = _query_pgvector_store(query_text, limit)
        if hits:
            return hits
        return _fallback_guidelines(query_text, limit)

    if backend == "hybrid":
        direct_hits = _query_pgvector_store(query_text, limit)
        lc_hits = _query_langchain_store(query_text, limit)
        if direct_hits or lc_hits:
            return _merge_hits(direct_hits, lc_hits, limit)
        return _fallback_guidelines(query_text, limit)

    hits = _query_pgvector_store(query_text, limit)
    if hits:
        return hits
    logger.info("Using fallback guideline corpus for query: {}", query_text)
    return _fallback_guidelines(query_text, limit)


def _format_source(hit: GuidelineHit) -> str:
    tags = []
    if hit.condition:
        tags.append(f"condition={hit.condition}")
    if hit.severity:
        tags.append(f"severity={hit.severity}")
    suffix = f" ({', '.join(tags)})" if tags else ""
    return f"{hit.source}{suffix}"


def build_retrieval_context(query_text: str, limit: int = 6) -> dict[str, Any]:
    """Return retrieval context and sources using pgvector/optional LangChain."""
    hits = search_guidelines(query_text, limit)
    blocks = []
    for idx, hit in enumerate(hits, 1):
        blocks.append(f"[{idx}] {_format_source(hit)}: {hit.content}")
    return {
        "context": "\n\n".join(blocks),
        "sources": [hit.source for hit in hits],
        "metadata": [
            {
                "source": hit.source,
                "title": hit.title,
                "condition": hit.condition,
                "severity": hit.severity,
            }
            for hit in hits
        ],
    }


def answer_with_langchain_qa(question: str) -> dict[str, Any]:
    if settings.rag_backend.lower().strip() != "langchain_qa":
        return {"answer": "LangChain QA disabled.", "sources": []}
    store = _langchain_store()
    llm = _langchain_llm()
    if store is None or llm is None:
        return {"answer": "LangChain QA unavailable.", "sources": []}
    retriever = store.as_retriever(search_kwargs={"k": settings.langchain_top_k})
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
    )
    result = qa({"query": question})
    source_docs = result.get("source_documents", [])
    sources = [doc.metadata.get("source", "langchain") for doc in source_docs]
    return {"answer": result.get("result", ""), "sources": sources}


def fetch_patient_facts(patient_id: str) -> dict[str, Any]:
    conditions = records_store.query_resources("Condition", patient_id)
    medications = records_store.query_resources("MedicationStatement", patient_id)
    allergies = records_store.query_resources("AllergyIntolerance", patient_id)
    observations = records_store.query_resources("Observation", patient_id)
    return {
        "patient_id": patient_id,
        "conditions": conditions,
        "medications": medications,
        "allergies": allergies,
        "observations": observations[:5],
    }


def summarize_patient_facts(facts: dict[str, Any]) -> str:
    """Format patient facts into a compact timeline string for retrieval / prompting."""
    parts: list[str] = []
    conditions = facts.get("conditions") or []
    medications = facts.get("medications") or []
    allergies = facts.get("allergies") or []
    observations = facts.get("observations") or []

    if conditions:
        names = [c.get("code") or c.get("display") or c.get("id", "") for c in conditions]
        parts.append("Active conditions: " + "; ".join(filter(None, names)))
    if medications:
        meds = [m.get("medicationCodeableConcept", {}).get("text") or m.get("code") or "" for m in medications]
        parts.append("Medications: " + "; ".join(filter(None, meds)))
    if allergies:
        al = [a.get("code") or a.get("display") or "" for a in allergies]
        parts.append("Allergies: " + "; ".join(filter(None, al)))
    if observations:
        obs_strings = []
        for obs in observations[:5]:
            code = obs.get("code", {}).get("text") or obs.get("code", {}).get("coding", [{}])[0].get("display") or ""
            val = ""
            if "valueQuantity" in obs:
                val = f"{obs['valueQuantity'].get('value')} {obs['valueQuantity'].get('unit', '')}".strip()
            elif "valueString" in obs:
                val = obs["valueString"]
            obs_strings.append(f"{code}: {val}".strip())
        parts.append("Recent observations: " + "; ".join(filter(None, obs_strings)))
    return " | ".join(parts)


def _build_fusion_text(
    symptoms_text: str | None,
    asr_text: str | None,
    image_summary: dict[str, Any] | None,
) -> str:
    parts: list[str] = []
    if symptoms_text:
        parts.append(symptoms_text.strip())
    if asr_text:
        parts.append(f"Audio transcript: {asr_text.strip()}")
    findings = (image_summary or {}).get("findings")
    if findings:
        parts.append(f"Image findings: {findings}")
    return " ".join(parts).strip()


def build_context(
    facts: dict[str, Any],
    request: TriageRequest,
    image_summary: dict[str, Any],
    asr_text: str | None,
    nlu_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fusion_text = _build_fusion_text(request.symptoms_text, asr_text, image_summary)
    query_text = fusion_text or request.symptoms_text or ""
    guideline_hits = search_guidelines(query_text) if query_text else []
    patient_timeline = summarize_patient_facts(facts)
    retrieval_ctx = build_retrieval_context(query_text) if query_text else {}
    return {
        "system": "You are SkinWatch, a safety-first assistant.",
        "patient_facts": facts,
        "patient_timeline": patient_timeline,
        "image_summary": image_summary,
        "audio_summary": asr_text,
        "symptoms_text": request.symptoms_text,
        "fusion_text": fusion_text,
        "nlu": nlu_payload or {},
        "retrieval_context": retrieval_ctx,
        "guidelines": [
            {
                "id": hit.id,
                "title": hit.title,
                "source": hit.source,
                "content": hit.content,
                "score": hit.score,
                "condition": hit.condition,
                "severity": hit.severity,
            }
            for hit in guideline_hits
        ],
        "questionnaire": request.questionnaire.model_dump() if request.questionnaire else None,
    }


@dataclass(frozen=True)
class RAGConfig:
    top_k: int = 6
    min_score: float = 0.15
    max_chars_per_passage: int = 1400


class RAGRetriever:
    """
    Canonical retrieval logic: filters, thresholds, truncation.
    """

    def __init__(self, store: VectorStore, embedder: Embedder, cfg: RAGConfig = RAGConfig()):
        self.store = store
        self.embedder = embedder
        self.cfg = cfg

    def retrieve(self, query: str, filters: dict[str, Any] | None = None) -> list[Passage]:
        query = (query or "").strip()
        if not query:
            return []

        embedding = self.embedder.embed_query(query)
        passages = self.store.similarity_search(
            query_embedding=embedding,
            k=self.cfg.top_k,
            filters=filters,
        )

        out: list[Passage] = []
        for passage in passages:
            if passage.score < self.cfg.min_score:
                continue
            text = (passage.text or "").strip()
            if len(text) > self.cfg.max_chars_per_passage:
                text = text[: self.cfg.max_chars_per_passage].rstrip() + "..."
            out.append(
                Passage(
                    id=passage.id,
                    text=text,
                    source=passage.source,
                    url=passage.url,
                    metadata=passage.metadata or {},
                    score=passage.score,
                )
            )
        return out
