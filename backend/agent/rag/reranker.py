"""Cross-encoder reranking for RAG retrieval results.

Reranks retrieved passages using a cross-encoder model that scores
(query, passage) pairs jointly — significantly more accurate than
bi-encoder similarity for top-k selection.

Supports:
- Cross-encoder models (e.g., ms-marco-MiniLM, BGE-reranker)
- LLM-based reranking (asks an LLM to rank passages)
- Reciprocal Rank Fusion (RRF) for merging multiple retrieval sources
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Protocol

from loguru import logger

from backend.agent.rag.types import Passage


class Reranker(Protocol):
    """Protocol for reranking implementations."""

    def rerank(self, query: str, passages: list[Passage], top_k: int = 5) -> list[Passage]: ...


@dataclass(frozen=True)
class RerankerConfig:
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 5
    min_score: float = 0.01
    batch_size: int = 32


# ── Cross-encoder reranker ─────────────────────────────────────────────


class CrossEncoderReranker:
    """Rerank using a sentence-transformers cross-encoder model.

    Cross-encoders process (query, passage) pairs jointly through a
    transformer, producing a relevance score. Much more accurate than
    bi-encoder cosine similarity but slower (hence used as a second stage).
    """

    def __init__(self, config: RerankerConfig = RerankerConfig()):
        self.config = config
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.config.model_name)
            logger.info("Loaded cross-encoder reranker: {}", self.config.model_name)
        except ImportError:
            logger.error("Install sentence-transformers: pip install sentence-transformers")
            raise

    def rerank(self, query: str, passages: list[Passage], top_k: int | None = None) -> list[Passage]:
        if not passages:
            return []
        self._ensure_loaded()
        top_k = top_k or self.config.top_k

        pairs = [(query, p.text) for p in passages]

        # Score in batches
        all_scores = []
        for i in range(0, len(pairs), self.config.batch_size):
            batch = pairs[i:i + self.config.batch_size]
            scores = self._model.predict(batch)
            all_scores.extend(scores.tolist() if hasattr(scores, "tolist") else list(scores))

        # Re-create passages with updated scores
        scored = []
        for passage, score in zip(passages, all_scores):
            if score >= self.config.min_score:
                scored.append(Passage(
                    id=passage.id,
                    text=passage.text,
                    source=passage.source,
                    url=passage.url,
                    metadata={**passage.metadata, "rerank_score": round(float(score), 4)},
                    score=float(score),
                ))

        scored.sort(key=lambda p: p.score, reverse=True)
        return scored[:top_k]


# ── LLM-based reranker ────────────────────────────────────────────────


class LLMReranker:
    """Rerank passages by asking an LLM to score relevance.

    Uses a structured prompt that asks the LLM to rate each passage's
    relevance on a 1-10 scale. More expensive but can leverage the LLM's
    deeper understanding of medical context.
    """

    PROMPT = """\
Rate the relevance of each passage to the query on a scale of 1-10.
Return JSON only: {{"scores": [<score1>, <score2>, ...]}}

Query: {query}

{passages_text}
"""

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model

    def rerank(self, query: str, passages: list[Passage], top_k: int = 5) -> list[Passage]:
        if not passages:
            return []

        passages_text = "\n".join(
            f"Passage {i + 1}: {p.text[:500]}" for i, p in enumerate(passages)
        )
        prompt = self.PROMPT.format(query=query, passages_text=passages_text)

        try:
            import json

            from openai import OpenAI
            client = OpenAI()
            resp = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=200,
                response_format={"type": "json_object"},
            )
            data = json.loads(resp.choices[0].message.content)
            scores = data.get("scores", [])
        except Exception as exc:
            logger.warning("LLM reranker failed: {}. Returning original order.", exc)
            return passages[:top_k]

        scored = []
        for i, passage in enumerate(passages):
            score = float(scores[i]) / 10.0 if i < len(scores) else 0.0
            scored.append(Passage(
                id=passage.id,
                text=passage.text,
                source=passage.source,
                url=passage.url,
                metadata={**passage.metadata, "llm_rerank_score": round(score, 4)},
                score=score,
            ))

        scored.sort(key=lambda p: p.score, reverse=True)
        return scored[:top_k]


# ── Reciprocal Rank Fusion ────────────────────────────────────────────


def reciprocal_rank_fusion(
    *ranked_lists: list[Passage],
    k: int = 60,
    top_n: int = 10,
) -> list[Passage]:
    """Merge multiple ranked lists using Reciprocal Rank Fusion (RRF).

    RRF score = Σ 1/(k + rank_i) across all lists.
    k=60 is the standard constant that balances contributions from
    different positions in the ranked lists.
    """
    rrf_scores: dict[str, float] = {}
    passage_map: dict[str, Passage] = {}

    for ranked_list in ranked_lists:
        for rank, passage in enumerate(ranked_list):
            pid = passage.id
            rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (k + rank + 1)
            if pid not in passage_map:
                passage_map[pid] = passage

    sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)

    results = []
    for pid in sorted_ids[:top_n]:
        p = passage_map[pid]
        results.append(Passage(
            id=p.id,
            text=p.text,
            source=p.source,
            url=p.url,
            metadata={**p.metadata, "rrf_score": round(rrf_scores[pid], 6)},
            score=rrf_scores[pid],
        ))
    return results


# ── Factory ────────────────────────────────────────────────────────────


def create_reranker(method: str = "cross-encoder", **kwargs: Any) -> Reranker:
    """Factory to create a reranker by name."""
    if method == "cross-encoder":
        config = RerankerConfig(**{k: v for k, v in kwargs.items() if hasattr(RerankerConfig, k)})
        return CrossEncoderReranker(config)
    elif method == "llm":
        return LLMReranker(model=kwargs.get("model", "gpt-4o-mini"))
    else:
        raise ValueError(f"Unknown reranker method: {method}")
