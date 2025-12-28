"""Chunk knowledge guidelines, embed them, and upsert into Postgres/pgvector."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Iterable

from loguru import logger
from sentence_transformers import SentenceTransformer
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError

from backend.api.app.settings import get_settings
from backend.db.models.tables import GUIDELINE_EMBEDDING_DIM, guideline_chunks

DEFAULT_POLICY_DIR = Path(__file__).resolve().parents[2] / "knowledge" / "sources" / "dermatology_guides"
SEVERITY_HINTS = {"mild", "moderate", "severe", "urgent", "emergency", "low", "medium", "high"}
DERM_ROOT = "dermatology"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest guideline markdown into pgvector")
    parser.add_argument("--guideline-dir", type=Path, default=DEFAULT_POLICY_DIR)
    parser.add_argument("--chunk-size", type=int, default=160, help="chunk size in tokens (direct) or chars (langchain)")
    parser.add_argument("--chunk-overlap", type=int, default=32, help="overlap in tokens (direct) or chars (langchain)")
    parser.add_argument("--limit-files", type=int, default=0, help="debug: only ingest first N files")
    parser.add_argument("--dry-run", action="store_true", help="parse/chunk only without writing to DB")
    parser.add_argument("--backend", choices=["direct", "langchain"], default="direct")
    parser.add_argument("--langchain-collection", type=str, default=None)
    parser.add_argument("--file-types", type=str, default="md", help="comma-separated: md,txt,pdf")
    parser.add_argument("--reset", action="store_true", help="drop existing LangChain collection")
    return parser.parse_args()


def tokenize(text: str) -> list[str]:
    return text.replace("\n", " ").split()


def chunk_text(text: str, chunk_size: int, overlap: int) -> Iterable[str]:
    words = tokenize(text)
    if not words:
        return
    start = 0
    total = len(words)
    while start < total:
        end = min(start + chunk_size, total)
        yield " ".join(words[start:end])
        if end == total:
            break
        start = max(0, end - overlap)


def normalize_title(path: Path) -> str:
    return path.stem.replace("_", " ").title()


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


def _extract_metadata(path: Path, base_dir: Path) -> dict[str, str | None]:
    rel = path.relative_to(base_dir)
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
        "title": normalize_title(path),
        "condition": _normalize_label(condition),
        "severity": severity,
    }


def embed_chunks(model: SentenceTransformer, guideline: Path, base_dir: Path, chunk_size: int, chunk_overlap: int):
    content = guideline.read_text(encoding="utf-8")
    meta = _extract_metadata(guideline, base_dir)
    for idx, chunk in enumerate(chunk_text(content, chunk_size, chunk_overlap)):
        vector = model.encode(chunk, normalize_embeddings=True)
        if vector.shape[0] != GUIDELINE_EMBEDDING_DIM:
            raise ValueError(
                f"Embedding dimension mismatch: expected {GUIDELINE_EMBEDDING_DIM}, got {vector.shape[0]}"
            )
        chunk_id = hashlib.sha256(f"{meta['source']}:{idx}".encode()).hexdigest()[:24]
        yield chunk_id, meta, chunk, idx, vector.tolist()


def _load_langchain_documents(guideline_dir: Path, file_types: list[str]):
    from langchain_community.document_loaders import PDFPlumberLoader, TextLoader

    docs = []
    for ext in file_types:
        for path in sorted(guideline_dir.rglob(f"*.{ext}")):
            if path.name.lower() == "readme.md":
                continue
            if ext.lower() == "pdf":
                loader = PDFPlumberLoader(str(path))
            else:
                loader = TextLoader(str(path), encoding="utf-8")
            docs.extend(loader.load())
    return docs


def _apply_doc_metadata(docs, base_dir: Path) -> None:
    for doc in docs:
        raw = doc.metadata.get("source", "")
        source_path = Path(raw)
        if not source_path.is_absolute():
            source_path = (base_dir / source_path).resolve()
        if not source_path.exists():
            continue
        meta = _extract_metadata(source_path, base_dir)
        doc.metadata.setdefault("title", meta["title"] or "Guideline")
        doc.metadata["source"] = meta["source"] or str(source_path.name)
        if meta.get("condition"):
            doc.metadata["condition"] = meta["condition"]
        if meta.get("severity"):
            doc.metadata["severity"] = meta["severity"]


def ingest_with_langchain(args: argparse.Namespace) -> None:
    from langchain_postgres import PGVector
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    settings = get_settings()
    collection = args.langchain_collection or settings.langchain_collection
    file_types = [ft.strip().lower() for ft in args.file_types.split(",") if ft.strip()]

    docs = _load_langchain_documents(args.guideline_dir, file_types)
    _apply_doc_metadata(docs, args.guideline_dir)
    if args.limit_files:
        docs = docs[: args.limit_files]
    if not docs:
        raise FileNotFoundError(f"No guideline files found in {args.guideline_dir} for {file_types}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    chunks = splitter.split_documents(docs)

    logger.info("LangChain ingest: {} docs -> {} chunks", len(docs), len(chunks))
    if args.dry_run:
        logger.info("Dry run complete; no chunks written.")
        return

    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    store = PGVector(
        embeddings=embeddings,
        connection=settings.database_url,
        collection_name=collection,
        pre_delete_collection=args.reset,
    )
    store.add_documents(chunks)
    logger.info("LangChain ingest complete into collection '{}'", collection)


def main() -> None:
    args = parse_args()
    settings = get_settings()

    if args.backend == "langchain":
        ingest_with_langchain(args)
        return

    engine = create_engine(settings.database_url, pool_pre_ping=True, future=True)
    model = SentenceTransformer(settings.embedding_model)

    files = [p for p in sorted(args.guideline_dir.rglob("*.md")) if p.name.lower() != "readme.md"]
    if args.limit_files:
        files = files[: args.limit_files]
    if not files:
        raise FileNotFoundError(f"No markdown guidelines found in {args.guideline_dir}")

    total_chunks = 0
    for guideline in files:
        for _ in chunk_text(guideline.read_text(encoding="utf-8"), args.chunk_size, args.chunk_overlap):
            total_chunks += 1
    logger.info("Preparing to ingest {} files (~{} chunks)", len(files), total_chunks)

    if args.dry_run:
        logger.info("Dry run complete; no chunks written.")
        return

    try:
        with engine.begin() as conn:
            for guideline in files:
                for chunk_id, meta, chunk, idx, vector in embed_chunks(
                    model, guideline, args.guideline_dir, args.chunk_size, args.chunk_overlap
                ):
                    stmt = insert(guideline_chunks).values(
                        id=chunk_id,
                        title=meta["title"],
                        source=meta["source"],
                        condition=meta.get("condition"),
                        severity=meta.get("severity"),
                        chunk_index=idx,
                        content=chunk,
                        embedding=vector,
                    )
                    stmt = stmt.on_conflict_do_update(
                        index_elements=[guideline_chunks.c.id],
                        set_={
                            "title": stmt.excluded.title,
                            "source": stmt.excluded.source,
                            "condition": stmt.excluded.condition,
                            "severity": stmt.excluded.severity,
                            "chunk_index": stmt.excluded.chunk_index,
                            "content": stmt.excluded.content,
                            "embedding": stmt.excluded.embedding,
                        },
                    )
                    conn.execute(stmt)
    except SQLAlchemyError as exc:  # pragma: no cover - external DB
        logger.error("Failed to ingest guidelines: {}", exc)
        raise

    logger.info("Ingested {} files into Postgres with pgvector", len(files))


if __name__ == "__main__":
    main()
