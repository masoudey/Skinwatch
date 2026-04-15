"""Hybrid BM25 + vector search for RAG retrieval.

Combines sparse lexical retrieval (BM25) with dense vector search for
better recall. BM25 excels at exact keyword matches (medical terms,
drug names) while vector search captures semantic similarity.

The results are fused using Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from backend.agent.rag.types import Passage


@dataclass(frozen=True)
class BM25Config:
    k1: float = 1.5       # term frequency saturation
    b: float = 0.75       # length normalization
    min_token_len: int = 2


class BM25Index:
    """In-memory BM25 index for fast lexical retrieval.

    Implements Okapi BM25 scoring — the standard sparse retrieval
    algorithm used by Elasticsearch and Lucene.
    """

    def __init__(self, config: BM25Config = BM25Config()):
        self.config = config
        self._docs: list[Passage] = []
        self._doc_freqs: Counter[str] = Counter()
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._avg_dl: float = 0.0
        self._n_docs: int = 0

    def _tokenize(self, text: str) -> list[str]:
        """Simple whitespace + lowercase tokenizer with medical term preservation."""
        tokens = re.findall(r"\b[a-z0-9]+(?:[-'][a-z0-9]+)*\b", text.lower())
        return [t for t in tokens if len(t) >= self.config.min_token_len]

    def index(self, passages: list[Passage]) -> None:
        """Build BM25 index from a list of passages."""
        self._docs = passages
        self._n_docs = len(passages)
        self._doc_term_freqs = []
        self._doc_lens = []
        self._doc_freqs = Counter()

        for passage in passages:
            tokens = self._tokenize(passage.text)
            tf = Counter(tokens)
            self._doc_term_freqs.append(tf)
            self._doc_lens.append(len(tokens))
            self._doc_freqs.update(set(tokens))

        total_len = sum(self._doc_lens)
        self._avg_dl = total_len / max(self._n_docs, 1)
        logger.debug("BM25 index built: {} docs, avg_dl={:.1f}", self._n_docs, self._avg_dl)

    def search(self, query: str, top_k: int = 10) -> list[Passage]:
        """Score all documents against query and return top-k."""
        if not self._docs:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores = []
        for i in range(self._n_docs):
            score = self._score_doc(query_tokens, i)
            scores.append((i, score))

        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in scores[:top_k]:
            if score <= 0:
                break
            p = self._docs[idx]
            results.append(Passage(
                id=p.id,
                text=p.text,
                source=p.source,
                url=p.url,
                metadata={**p.metadata, "bm25_score": round(score, 4)},
                score=score,
            ))
        return results

    def _score_doc(self, query_tokens: list[str], doc_idx: int) -> float:
        """Compute BM25 score for a single document."""
        k1 = self.config.k1
        b = self.config.b
        dl = self._doc_lens[doc_idx]
        tf_map = self._doc_term_freqs[doc_idx]

        score = 0.0
        for term in query_tokens:
            if term not in tf_map:
                continue
            tf = tf_map[term]
            df = self._doc_freqs.get(term, 0)
            idf = math.log((self._n_docs - df + 0.5) / (df + 0.5) + 1.0)
            tf_norm = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / max(self._avg_dl, 1)))
            score += idf * tf_norm
        return score


# ── Hybrid search ─────────────────────────────────────────────────────


@dataclass
class HybridSearchConfig:
    vector_weight: float = 0.6
    bm25_weight: float = 0.4
    rrf_k: int = 60
    top_k: int = 10
    use_rrf: bool = True  # True = RRF fusion, False = weighted score fusion


class HybridSearcher:
    """Combine BM25 and vector search with score fusion.

    Two fusion strategies:
    1. **RRF** (Reciprocal Rank Fusion) — rank-based, no score normalization needed
    2. **Weighted score fusion** — normalize scores to [0,1] then combine
    """

    def __init__(self, bm25_index: BM25Index, config: HybridSearchConfig = HybridSearchConfig()):
        self.bm25 = bm25_index
        self.config = config

    def search(
        self,
        query: str,
        vector_results: list[Passage],
        top_k: int | None = None,
    ) -> list[Passage]:
        """Run hybrid search combining BM25 and pre-computed vector results."""
        top_k = top_k or self.config.top_k

        bm25_results = self.bm25.search(query, top_k=top_k * 2)

        if self.config.use_rrf:
            return self._rrf_fusion(bm25_results, vector_results, top_k)
        return self._weighted_fusion(bm25_results, vector_results, top_k)

    def _rrf_fusion(
        self,
        bm25_results: list[Passage],
        vector_results: list[Passage],
        top_k: int,
    ) -> list[Passage]:
        """Reciprocal Rank Fusion."""
        k = self.config.rrf_k
        scores: dict[str, float] = {}
        passage_map: dict[str, Passage] = {}

        for rank, p in enumerate(bm25_results):
            scores[p.id] = scores.get(p.id, 0) + self.config.bm25_weight / (k + rank + 1)
            passage_map.setdefault(p.id, p)

        for rank, p in enumerate(vector_results):
            scores[p.id] = scores.get(p.id, 0) + self.config.vector_weight / (k + rank + 1)
            passage_map.setdefault(p.id, p)

        sorted_ids = sorted(scores, key=scores.get, reverse=True)
        results = []
        for pid in sorted_ids[:top_k]:
            p = passage_map[pid]
            results.append(Passage(
                id=p.id,
                text=p.text,
                source=p.source,
                url=p.url,
                metadata={
                    **p.metadata,
                    "hybrid_score": round(scores[pid], 6),
                    "fusion": "rrf",
                },
                score=scores[pid],
            ))
        return results

    def _weighted_fusion(
        self,
        bm25_results: list[Passage],
        vector_results: list[Passage],
        top_k: int,
    ) -> list[Passage]:
        """Weighted score fusion with min-max normalization."""
        def _normalize(passages: list[Passage]) -> dict[str, float]:
            if not passages:
                return {}
            scores = [p.score for p in passages]
            lo, hi = min(scores), max(scores)
            rng = hi - lo if hi > lo else 1.0
            return {p.id: (p.score - lo) / rng for p in passages}

        bm25_norm = _normalize(bm25_results)
        vec_norm = _normalize(vector_results)

        passage_map: dict[str, Passage] = {}
        for p in bm25_results + vector_results:
            passage_map.setdefault(p.id, p)

        all_ids = set(bm25_norm) | set(vec_norm)
        combined = {}
        for pid in all_ids:
            b = bm25_norm.get(pid, 0.0) * self.config.bm25_weight
            v = vec_norm.get(pid, 0.0) * self.config.vector_weight
            combined[pid] = b + v

        sorted_ids = sorted(combined, key=combined.get, reverse=True)
        results = []
        for pid in sorted_ids[:top_k]:
            p = passage_map[pid]
            results.append(Passage(
                id=p.id,
                text=p.text,
                source=p.source,
                url=p.url,
                metadata={
                    **p.metadata,
                    "hybrid_score": round(combined[pid], 6),
                    "bm25_contrib": round(bm25_norm.get(pid, 0.0), 4),
                    "vector_contrib": round(vec_norm.get(pid, 0.0), 4),
                    "fusion": "weighted",
                },
                score=combined[pid],
            ))
        return results
