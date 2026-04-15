"""Active learning loop for efficient annotation prioritization.

Selects the most informative unlabeled samples for human review using
uncertainty sampling, diversity sampling, and committee disagreement.

Strategies:
- **Uncertainty sampling**: Highest entropy or lowest max-probability
- **Margin sampling**: Smallest gap between top-2 predictions
- **Committee disagreement**: Multiple model checkpoints vote, pick
  samples with most disagreement (Query-by-Committee)
- **Diversity sampling**: Cluster embeddings, pick from underrepresented
  clusters to maximize coverage

Usage::

    python -m ml.labeling.scripts.active_learning \
        --unlabeled ml/labeling/datasets/unlabeled_pool.jsonl \
        --model-path ml/models/nlu/intent \
        --strategy uncertainty \
        --budget 50 \
        --output ml/labeling/datasets/to_annotate.jsonl
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

DATASETS_DIR = Path(__file__).resolve().parents[1] / "datasets"


class Strategy(str, Enum):
    UNCERTAINTY = "uncertainty"
    MARGIN = "margin"
    COMMITTEE = "committee"
    DIVERSITY = "diversity"
    HYBRID = "hybrid"


@dataclass
class ScoredSample:
    index: int
    text: str
    score: float
    strategy: str
    metadata: dict[str, Any]


# ── Scoring strategies ─────────────────────────────────────────────────


def _entropy(probs: np.ndarray) -> np.ndarray:
    """Per-sample entropy over class probabilities."""
    eps = 1e-10
    safe = np.clip(probs, eps, 1.0)
    return -np.sum(safe * np.log(safe), axis=-1)


def uncertainty_scores(probs: np.ndarray) -> np.ndarray:
    """Higher score = more uncertain (entropy-based)."""
    return _entropy(probs)


def margin_scores(probs: np.ndarray) -> np.ndarray:
    """Lower margin between top-2 predictions = more informative.

    Returns inverted margin so higher score = more informative.
    """
    sorted_probs = np.sort(probs, axis=-1)
    margins = sorted_probs[:, -1] - sorted_probs[:, -2]
    return 1.0 - margins


def committee_scores(all_probs: list[np.ndarray]) -> np.ndarray:
    """Disagreement among committee members (vote entropy).

    all_probs: list of (n_samples, n_classes) arrays from K models.
    """
    predictions = np.stack([p.argmax(axis=-1) for p in all_probs], axis=0)  # (K, n_samples)
    n_samples = predictions.shape[1]
    n_classes = all_probs[0].shape[1]
    k = len(all_probs)

    scores = np.zeros(n_samples)
    for i in range(n_samples):
        votes = predictions[:, i]
        counts = np.bincount(votes, minlength=n_classes).astype(float) / k
        scores[i] = _entropy(counts.reshape(1, -1))[0]
    return scores


def diversity_scores(
    embeddings: np.ndarray,
    n_clusters: int = 10,
) -> np.ndarray:
    """Score samples by distance from cluster centroids (core-set approach).

    Samples far from any centroid are in under-explored regions.
    """
    from sklearn.cluster import MiniBatchKMeans

    n_clusters = min(n_clusters, len(embeddings))
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, n_init=3)
    kmeans.fit(embeddings)

    distances = kmeans.transform(embeddings)  # (n_samples, n_clusters)
    min_distances = distances.min(axis=1)  # distance to nearest centroid
    return min_distances


def hybrid_scores(
    probs: np.ndarray,
    embeddings: np.ndarray | None = None,
    uncertainty_weight: float = 0.5,
    diversity_weight: float = 0.5,
) -> np.ndarray:
    """Combine uncertainty and diversity for balanced selection."""
    unc = uncertainty_scores(probs)
    unc_norm = (unc - unc.min()) / max(unc.max() - unc.min(), 1e-8)

    if embeddings is not None:
        div = diversity_scores(embeddings)
        div_norm = (div - div.min()) / max(div.max() - div.min(), 1e-8)
        return uncertainty_weight * unc_norm + diversity_weight * div_norm
    return unc_norm


# ── Selection ──────────────────────────────────────────────────────────


def select_samples(
    samples: list[dict],
    probs: np.ndarray,
    budget: int,
    strategy: Strategy = Strategy.UNCERTAINTY,
    embeddings: np.ndarray | None = None,
    committee_probs: list[np.ndarray] | None = None,
    text_field: str = "text",
) -> list[ScoredSample]:
    """Select the top-budget samples according to the chosen strategy."""
    if strategy == Strategy.UNCERTAINTY:
        scores = uncertainty_scores(probs)
    elif strategy == Strategy.MARGIN:
        scores = margin_scores(probs)
    elif strategy == Strategy.COMMITTEE:
        if committee_probs is None:
            logger.warning("No committee probs provided, falling back to uncertainty")
            scores = uncertainty_scores(probs)
        else:
            scores = committee_scores(committee_probs)
    elif strategy == Strategy.DIVERSITY:
        if embeddings is None:
            logger.warning("No embeddings provided, falling back to uncertainty")
            scores = uncertainty_scores(probs)
        else:
            scores = diversity_scores(embeddings)
    elif strategy == Strategy.HYBRID:
        scores = hybrid_scores(probs, embeddings)
    else:
        scores = uncertainty_scores(probs)

    top_indices = np.argsort(scores)[::-1][:budget]

    selected = []
    for idx in top_indices:
        idx_int = int(idx)
        sample = samples[idx_int]
        pred_class = int(probs[idx_int].argmax())
        selected.append(ScoredSample(
            index=idx_int,
            text=(sample.get(text_field) or "")[:300],
            score=float(scores[idx_int]),
            strategy=strategy.value,
            metadata={
                "predicted_class": pred_class,
                "max_prob": float(probs[idx_int].max()),
                "entropy": float(_entropy(probs[idx_int:idx_int + 1])[0]),
            },
        ))
    return selected


def get_model_predictions(
    samples: list[dict],
    model_path: Path,
    text_field: str = "text",
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run inference on unlabeled samples, return (probs, embeddings)."""
    try:
        from ml.inference.pipelines.intent_pipeline import IntentPipeline
        pipeline = IntentPipeline(model_path)
        pipeline.load()
    except Exception as exc:
        logger.error("Failed to load model from {}: {}", model_path, exc)
        raise

    all_probs = []
    all_embeddings = []
    texts = [s.get(text_field, "") for s in samples]

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        results = [pipeline.predict(t) for t in batch]
        for r in results:
            all_probs.append(r.probabilities if hasattr(r, "probabilities") else [])

    probs = np.array(all_probs) if all_probs else np.zeros((len(samples), 1))

    # Try to get embeddings for diversity sampling
    embeddings = None
    try:
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = encoder.encode(texts, batch_size=batch_size, show_progress_bar=False)
    except Exception:
        logger.info("Could not compute embeddings for diversity sampling")

    return probs, embeddings


# ── CLI ────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SkinWatch active learning sample selector")
    parser.add_argument("--unlabeled", type=Path, required=True, help="Unlabeled pool JSONL")
    parser.add_argument("--model-path", type=Path, required=True, help="Path to trained model")
    parser.add_argument("--strategy", type=Strategy, default=Strategy.UNCERTAINTY,
                        choices=list(Strategy))
    parser.add_argument("--budget", type=int, default=50, help="Number of samples to select")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--output", type=Path, default=DATASETS_DIR / "to_annotate.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    samples: list[dict] = []
    with args.unlabeled.open() as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))

    if not samples:
        print(f"No samples in {args.unlabeled}")
        return

    logger.info("Running inference on {} unlabeled samples...", len(samples))
    probs, embeddings = get_model_predictions(samples, args.model_path, args.text_field)

    budget = min(args.budget, len(samples))
    selected = select_samples(
        samples, probs, budget,
        strategy=args.strategy,
        embeddings=embeddings,
        text_field=args.text_field,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for s in selected:
            record = {
                "text": s.text,
                "al_score": round(s.score, 4),
                "al_strategy": s.strategy,
                "predicted_class": s.metadata.get("predicted_class"),
                "max_prob": round(s.metadata.get("max_prob", 0), 4),
                "original_index": s.index,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\nActive learning — selected {len(selected)}/{len(samples)} samples")
    print(f"Strategy: {args.strategy.value}  Budget: {budget}")
    print(f"Score range: {selected[-1].score:.4f} – {selected[0].score:.4f}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
