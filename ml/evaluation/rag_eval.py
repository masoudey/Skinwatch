"""Evaluate RAG retrieval quality and answer faithfulness.

Computes Recall@k, MRR, NDCG, and lexical faithfulness scoring.

Usage::

    python -m ml.evaluation.rag_eval \\
        --eval-dataset ml/evaluation/datasets/rag_eval_cases.jsonl \\
        --output ml/evaluation/reports/rag_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

ARTIFACTS_DIR = Path(__file__).resolve().parent / "reports"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SkinWatch RAG retrieval")
    parser.add_argument("--eval-dataset", type=Path,
                        default=Path("ml/evaluation/datasets/rag_eval_cases.jsonl"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ARTIFACTS_DIR / "rag_report.json")
    parser.add_argument("--use-live-retriever", action="store_true")
    return parser.parse_args()


# ── IR metrics ──────────────────────────────────────────────────────────


def recall_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & set(relevant)) / len(relevant)


def precision_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    top = retrieved[:k]
    if not top:
        return 0.0
    return sum(1 for d in top if d in set(relevant)) / len(top)


def mrr(retrieved: list[str], relevant: list[str]) -> float:
    rel = set(relevant)
    for i, doc_id in enumerate(retrieved):
        if doc_id in rel:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    rel = set(relevant)
    top = retrieved[:k]
    dcg = sum((1.0 if d in rel else 0.0) / math.log2(i + 2) for i, d in enumerate(top))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / idcg if idcg > 0 else 0.0


def compute_retrieval_metrics(cases: list[dict], k: int = 5) -> dict[str, Any]:
    recalls, precisions, mrrs, ndcgs = [], [], [], []
    for case in cases:
        ret = case.get("retrieved_doc_ids", [])
        rel = case.get("relevant_doc_ids", [])
        if not rel:
            continue
        recalls.append(recall_at_k(ret, rel, k))
        precisions.append(precision_at_k(ret, rel, k))
        mrrs.append(mrr(ret, rel))
        ndcgs.append(ndcg_at_k(ret, rel, k))

    n = len(recalls)
    return {
        "n_queries": n,
        f"recall@{k}": round(float(np.mean(recalls)), 4) if recalls else 0.0,
        f"precision@{k}": round(float(np.mean(precisions)), 4) if precisions else 0.0,
        "mrr": round(float(np.mean(mrrs)), 4) if mrrs else 0.0,
        f"ndcg@{k}": round(float(np.mean(ndcgs)), 4) if ndcgs else 0.0,
    }


# ── Faithfulness ────────────────────────────────────────────────────────


def sentence_overlap_faithfulness(answer: str, source_passages: list[str]) -> float:
    """Fraction of answer sentences grounded in source passages (lexical overlap)."""
    if not answer or not source_passages:
        return 0.0
    source_words = set(" ".join(source_passages).lower().split())
    sentences = [s.strip() for s in re.split(r"[.!?]+", answer) if len(s.strip()) > 10]
    if not sentences:
        return 1.0
    grounded = 0
    for sent in sentences:
        content = {w for w in sent.lower().split() if len(w) > 3}
        if not content or len(content & source_words) / len(content) > 0.5:
            grounded += 1
    return grounded / len(sentences)


def compute_faithfulness_metrics(cases: list[dict]) -> dict[str, Any]:
    scores = []
    for case in cases:
        answer = case.get("generated_answer", "")
        sources = case.get("source_passages", [])
        if answer and sources:
            scores.append(sentence_overlap_faithfulness(answer, sources))
    if not scores:
        return {"n_evaluated": 0, "avg_faithfulness": None}
    return {
        "n_evaluated": len(scores),
        "avg_faithfulness": round(float(np.mean(scores)), 4),
        "min_faithfulness": round(float(np.min(scores)), 4),
        "pct_above_0.7": round(sum(1 for s in scores if s >= 0.7) / len(scores), 4),
    }


# ── Main ────────────────────────────────────────────────────────────────


def main() -> None:
    args = parse_args()
    path = args.eval_dataset
    cases: list[dict] = []
    if path.exists():
        with path.open() as f:
            cases = [json.loads(line) for line in f if line.strip()]

    if not cases:
        print("No eval cases. Create", str(args.eval_dataset))
        return

    if args.use_live_retriever:
        from backend.agent.rag.retriever import RAGRetriever
        retriever = RAGRetriever()
        for case in cases:
            results = retriever.retrieve(case["query"], top_k=args.top_k)
            case["retrieved_doc_ids"] = [r.get("id", r.get("source", "")) for r in results]
            case["source_passages"] = [r.get("content", "") for r in results]

    ret = compute_retrieval_metrics(cases, k=args.top_k)
    faith = compute_faithfulness_metrics(cases)
    report = {"n_cases": len(cases), "top_k": args.top_k, "retrieval": ret, "faithfulness": faith}

    print(f"\nRAG eval – {len(cases)} queries")
    print(f"Recall@{args.top_k}: {ret.get(f'recall@{args.top_k}')}  MRR: {ret['mrr']}  NDCG@{args.top_k}: {ret.get(f'ndcg@{args.top_k}')}")
    if faith.get("avg_faithfulness") is not None:
        print(f"Faithfulness: {faith['avg_faithfulness']}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
