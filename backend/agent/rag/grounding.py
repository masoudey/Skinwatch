"""Grounding enforcement and hallucination detection for RAG outputs.

Ensures that LLM-generated triage responses are grounded in retrieved
passages. Detects unsupported claims and enforces citation requirements.

Techniques:
- Sentence-level entailment checking (NLI-based)
- Lexical overlap grounding score
- Citation verification (every claim needs a source)
- Confidence calibration flags
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from backend.agent.rag.types import Passage


@dataclass
class GroundingResult:
    """Result of grounding verification for a response."""

    overall_score: float  # 0.0–1.0
    grounded: bool
    n_sentences: int
    n_grounded: int
    n_ungrounded: int
    ungrounded_sentences: list[str]
    citation_coverage: float  # fraction of sentences with citations
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GroundingConfig:
    min_grounding_score: float = 0.6
    min_overlap_ratio: float = 0.4
    require_citations: bool = True
    min_citation_coverage: float = 0.5
    stop_words: frozenset[str] = frozenset({
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "need", "dare", "ought",
        "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
        "as", "into", "through", "during", "before", "after", "above",
        "below", "between", "out", "off", "over", "under", "again",
        "further", "then", "once", "and", "but", "or", "nor", "not", "so",
        "very", "just", "than", "too", "also", "that", "this", "these",
        "those", "it", "its", "they", "them", "their", "your", "you",
        "we", "our", "i", "my", "me", "he", "she", "his", "her",
    })


# ── Sentence splitting ────────────────────────────────────────────────


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences, filtering out very short fragments."""
    raw = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in raw if len(s.strip()) > 15]


def _extract_content_words(text: str, stop_words: frozenset[str]) -> set[str]:
    """Extract content words (non-stop, len > 2)."""
    words = re.findall(r"\b[a-z]{3,}\b", text.lower())
    return {w for w in words if w not in stop_words}


# ── Lexical grounding ─────────────────────────────────────────────────


def lexical_grounding_score(
    sentence: str,
    source_texts: list[str],
    config: GroundingConfig = GroundingConfig(),
) -> float:
    """Check if a sentence is lexically grounded in source passages.

    Returns overlap ratio of content words found in sources.
    """
    sent_words = _extract_content_words(sentence, config.stop_words)
    if not sent_words:
        return 1.0  # trivial sentence, consider grounded

    source_words = set()
    for src in source_texts:
        source_words |= _extract_content_words(src, config.stop_words)

    if not source_words:
        return 0.0

    overlap = len(sent_words & source_words)
    return overlap / len(sent_words)


# ── NLI-based grounding ──────────────────────────────────────────────


class NLIGroundingChecker:
    """Use an NLI (Natural Language Inference) model to check entailment.

    For each (source, claim) pair, classifies as:
    - entailment (grounded)
    - contradiction (hallucination)
    - neutral (unsupported)
    """

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-base"):
        self.model_name = model_name
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
            logger.info("Loaded NLI grounding model: {}", self.model_name)
        except ImportError:
            logger.warning("sentence-transformers not available for NLI grounding")
            self._model = None

    def check_entailment(self, premise: str, hypothesis: str) -> dict[str, float]:
        """Check if premise entails hypothesis.

        Returns dict with 'contradiction', 'entailment', 'neutral' scores.
        """
        self._ensure_loaded()
        if self._model is None:
            return {"entailment": 0.5, "neutral": 0.5, "contradiction": 0.0}

        scores = self._model.predict([(premise, hypothesis)])
        if hasattr(scores, "tolist"):
            scores = scores.tolist()

        # Cross-encoder NLI models typically output 3 logits
        if isinstance(scores[0], list) and len(scores[0]) == 3:
            import numpy as np
            logits = np.array(scores[0])
            exp = np.exp(logits - logits.max())
            probs = exp / exp.sum()
            return {
                "contradiction": float(probs[0]),
                "entailment": float(probs[1]),
                "neutral": float(probs[2]),
            }

        # Some models output a single score
        score = float(scores[0]) if isinstance(scores[0], (int, float)) else float(scores[0][0])
        return {"entailment": score, "neutral": 1.0 - score, "contradiction": 0.0}

    def is_grounded(self, claim: str, sources: list[str], threshold: float = 0.5) -> bool:
        """Check if any source entails the claim."""
        for src in sources:
            result = self.check_entailment(src, claim)
            if result.get("entailment", 0) >= threshold:
                return True
        return False


# ── Citation verification ─────────────────────────────────────────────


def _has_citation(sentence: str) -> bool:
    """Check if a sentence contains a citation marker like [1], [2], etc."""
    return bool(re.search(r"\[\d+\]", sentence))


def check_citation_coverage(response: str) -> float:
    """Fraction of substantive sentences that contain citation markers."""
    sentences = _split_sentences(response)
    if not sentences:
        return 1.0
    cited = sum(1 for s in sentences if _has_citation(s))
    return cited / len(sentences)


# ── Main grounding check ─────────────────────────────────────────────


def verify_grounding(
    response: str,
    passages: list[Passage],
    config: GroundingConfig = GroundingConfig(),
    use_nli: bool = False,
) -> GroundingResult:
    """Verify that a response is grounded in the provided passages.

    Combines lexical overlap and optionally NLI-based entailment checking.
    """
    sentences = _split_sentences(response)
    source_texts = [p.text for p in passages]

    if not sentences:
        return GroundingResult(
            overall_score=1.0, grounded=True,
            n_sentences=0, n_grounded=0, n_ungrounded=0,
            ungrounded_sentences=[], citation_coverage=1.0,
        )

    nli_checker = NLIGroundingChecker() if use_nli else None

    grounded_count = 0
    ungrounded = []
    per_sentence = []

    for sent in sentences:
        lex_score = lexical_grounding_score(sent, source_texts, config)
        nli_grounded = True

        if nli_checker and lex_score < 0.8:
            nli_grounded = nli_checker.is_grounded(sent, source_texts)

        is_grounded = lex_score >= config.min_overlap_ratio and nli_grounded
        if is_grounded:
            grounded_count += 1
        else:
            ungrounded.append(sent[:200])

        per_sentence.append({
            "sentence": sent[:200],
            "lexical_score": round(lex_score, 4),
            "nli_grounded": nli_grounded if nli_checker else None,
            "grounded": is_grounded,
        })

    overall = grounded_count / len(sentences)
    citation_cov = check_citation_coverage(response) if config.require_citations else 1.0

    grounded_flag = overall >= config.min_grounding_score
    if config.require_citations and citation_cov < config.min_citation_coverage:
        grounded_flag = False

    return GroundingResult(
        overall_score=round(overall, 4),
        grounded=grounded_flag,
        n_sentences=len(sentences),
        n_grounded=grounded_count,
        n_ungrounded=len(ungrounded),
        ungrounded_sentences=ungrounded[:10],
        citation_coverage=round(citation_cov, 4),
        details={"per_sentence": per_sentence},
    )


# ── Post-processing ──────────────────────────────────────────────────


def add_grounding_warnings(
    response: str,
    grounding_result: GroundingResult,
) -> str:
    """Append grounding warnings to a response if needed."""
    warnings = []
    if not grounding_result.grounded:
        if grounding_result.overall_score < 0.5:
            warnings.append(
                "⚠️ This response may contain information not fully supported "
                "by medical guidelines. Please verify with a healthcare provider."
            )
        if grounding_result.citation_coverage < 0.3:
            warnings.append(
                "Note: Some statements in this response lack specific citations "
                "to source materials."
            )

    if warnings:
        return response + "\n\n" + "\n".join(warnings)
    return response
