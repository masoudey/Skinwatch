"""(Deprecated) Build a FAISS index over cleaned chunks for RAG.

Runtime retrieval now uses Postgres/pgvector via knowledge.ingest.ingest_docs.
Keep this only if you need an offline FAISS index for experiments."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build FAISS index for RAG")
    parser.add_argument("--clean-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("models/faiss_kb"))
    parser.add_argument("--embedding-model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    texts: list[str] = []
    metas: list[dict] = []
    for fp in glob.glob(str(args.clean_dir / "*.json")):
        items = json.loads(Path(fp).read_text(encoding="utf-8"))
        for it in items:
            texts.append(it["text"])
            metas.append({"source": it["source"], "chunk_id": it["chunk_id"]})

    if not texts:
        raise ValueError("No cleaned chunks found; run clean_and_chunk first.")

    embedder = SentenceTransformer(args.embedding_model)
    emb = embedder.encode(
        texts,
        batch_size=64,
        convert_to_numpy=True,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb.astype(np.float32))

    faiss.write_index(index, str(args.out_dir / "index.faiss"))
    (args.out_dir / "meta.json").write_text(json.dumps(metas, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "config.json").write_text(
        json.dumps({"embedding_model": args.embedding_model}, indent=2),
        encoding="utf-8",
    )
    print(f"✅ FAISS saved: {args.out_dir}")


if __name__ == "__main__":
    main()
