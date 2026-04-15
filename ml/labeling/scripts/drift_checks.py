"""Data and model drift detection for SkinWatch ML pipelines.

Detects distribution shifts in input features (data drift) and model
predictions (concept drift) using statistical tests and embedding
distance metrics.

Supports:
- PSI (Population Stability Index) for categorical/binned features
- KS test for continuous features
- Embedding drift via cosine distance of centroids
- Prediction distribution monitoring

Usage::

    python -m ml.labeling.scripts.drift_checks \
        --reference ml/labeling/datasets/reference_embeddings.npz \
        --current ml/labeling/datasets/current_embeddings.npz \
        --output ml/labeling/reports/drift_report.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from scipy import stats

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"

# ── Thresholds ──────────────────────────────────────────────────────────

PSI_WARNING = 0.10
PSI_CRITICAL = 0.25
KS_P_VALUE_THRESHOLD = 0.05
EMBEDDING_DRIFT_WARNING = 0.15
EMBEDDING_DRIFT_CRITICAL = 0.30


@dataclass
class DriftResult:
    """Result of a single drift check."""

    feature: str
    method: str
    statistic: float
    threshold: float
    drifted: bool
    severity: str  # "none" | "warning" | "critical"
    details: dict[str, Any] = field(default_factory=dict)


# ── PSI (Population Stability Index) ───────────────────────────────────


def _compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Compute PSI between two 1-D distributions.

    PSI < 0.10 → no significant change
    PSI 0.10–0.25 → moderate shift (warning)
    PSI > 0.25 → significant shift (critical)
    """
    eps = 1e-6
    breakpoints = np.histogram_bin_edges(reference, bins=n_bins)
    ref_counts = np.histogram(reference, bins=breakpoints)[0].astype(float) + eps
    cur_counts = np.histogram(current, bins=breakpoints)[0].astype(float) + eps
    ref_pct = ref_counts / ref_counts.sum()
    cur_pct = cur_counts / cur_counts.sum()
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return psi


def check_psi(
    reference: np.ndarray,
    current: np.ndarray,
    feature_name: str = "feature",
    n_bins: int = 10,
) -> DriftResult:
    """Run PSI drift check on a single feature."""
    psi = _compute_psi(reference, current, n_bins)
    if psi >= PSI_CRITICAL:
        severity = "critical"
    elif psi >= PSI_WARNING:
        severity = "warning"
    else:
        severity = "none"
    return DriftResult(
        feature=feature_name,
        method="psi",
        statistic=round(psi, 6),
        threshold=PSI_WARNING,
        drifted=psi >= PSI_WARNING,
        severity=severity,
    )


# ── KS Test ────────────────────────────────────────────────────────────


def check_ks(
    reference: np.ndarray,
    current: np.ndarray,
    feature_name: str = "feature",
) -> DriftResult:
    """Run two-sample Kolmogorov-Smirnov test for drift."""
    ks_stat, p_value = stats.ks_2samp(reference, current)
    drifted = p_value < KS_P_VALUE_THRESHOLD
    return DriftResult(
        feature=feature_name,
        method="ks_test",
        statistic=round(float(ks_stat), 6),
        threshold=KS_P_VALUE_THRESHOLD,
        drifted=drifted,
        severity="warning" if drifted else "none",
        details={"p_value": round(float(p_value), 6)},
    )


# ── Embedding drift ───────────────────────────────────────────────────


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance between two vectors."""
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 1.0
    return float(1.0 - dot / norm)


def check_embedding_drift(
    reference_embeddings: np.ndarray,
    current_embeddings: np.ndarray,
    feature_name: str = "embeddings",
) -> DriftResult:
    """Detect drift by comparing embedding centroids (cosine distance).

    Also reports per-dimension KS statistics for the top drifted dimensions.
    """
    ref_centroid = reference_embeddings.mean(axis=0)
    cur_centroid = current_embeddings.mean(axis=0)
    distance = _cosine_distance(ref_centroid, cur_centroid)

    if distance >= EMBEDDING_DRIFT_CRITICAL:
        severity = "critical"
    elif distance >= EMBEDDING_DRIFT_WARNING:
        severity = "warning"
    else:
        severity = "none"

    # Find top-5 drifted dimensions by KS statistic
    n_dims = min(reference_embeddings.shape[1], current_embeddings.shape[1])
    dim_stats = []
    for d in range(n_dims):
        ks_stat, _ = stats.ks_2samp(reference_embeddings[:, d], current_embeddings[:, d])
        dim_stats.append((d, float(ks_stat)))
    dim_stats.sort(key=lambda x: x[1], reverse=True)
    top_dims = {f"dim_{d}": round(s, 4) for d, s in dim_stats[:5]}

    return DriftResult(
        feature=feature_name,
        method="embedding_centroid_cosine",
        statistic=round(distance, 6),
        threshold=EMBEDDING_DRIFT_WARNING,
        drifted=distance >= EMBEDDING_DRIFT_WARNING,
        severity=severity,
        details={
            "ref_n": reference_embeddings.shape[0],
            "cur_n": current_embeddings.shape[0],
            "embedding_dim": n_dims,
            "top_drifted_dims": top_dims,
        },
    )


# ── Prediction drift ──────────────────────────────────────────────────


def check_prediction_drift(
    reference_preds: np.ndarray,
    current_preds: np.ndarray,
    labels: list[str] | None = None,
) -> DriftResult:
    """Check drift in model prediction distributions using PSI + chi-squared."""
    if labels is None:
        all_labels = sorted(set(reference_preds.tolist()) | set(current_preds.tolist()))
    else:
        all_labels = labels

    ref_counts = np.array([np.sum(reference_preds == lb) for lb in all_labels], dtype=float)
    cur_counts = np.array([np.sum(current_preds == lb) for lb in all_labels], dtype=float)

    # PSI on prediction distribution
    eps = 1e-6
    ref_freq = ref_counts / max(ref_counts.sum(), 1) + eps
    cur_freq = cur_counts / max(cur_counts.sum(), 1) + eps
    ref_freq = ref_freq / ref_freq.sum()
    cur_freq = cur_freq / cur_freq.sum()
    psi = float(np.sum((cur_freq - ref_freq) * np.log(cur_freq / ref_freq)))

    # Chi-squared test
    expected = ref_counts * (cur_counts.sum() / max(ref_counts.sum(), 1))
    expected = np.where(expected < 1, 1, expected)
    chi2, p_value = stats.chisquare(cur_counts, f_exp=expected)

    if psi >= PSI_CRITICAL:
        severity = "critical"
    elif psi >= PSI_WARNING:
        severity = "warning"
    else:
        severity = "none"

    per_label = {}
    for i, lb in enumerate(all_labels):
        per_label[str(lb)] = {
            "ref_pct": round(float(ref_freq[i]), 4),
            "cur_pct": round(float(cur_freq[i]), 4),
        }

    return DriftResult(
        feature="predictions",
        method="prediction_psi",
        statistic=round(psi, 6),
        threshold=PSI_WARNING,
        drifted=psi >= PSI_WARNING,
        severity=severity,
        details={
            "chi2": round(float(chi2), 4),
            "chi2_p_value": round(float(p_value), 6),
            "per_label": per_label,
        },
    )


# ── Full pipeline ─────────────────────────────────────────────────────


def run_drift_suite(
    reference_embeddings: np.ndarray,
    current_embeddings: np.ndarray,
    reference_preds: np.ndarray | None = None,
    current_preds: np.ndarray | None = None,
    feature_names: list[str] | None = None,
) -> dict[str, Any]:
    """Run all drift checks and return a summary report."""
    results: list[DriftResult] = []

    # Embedding drift
    results.append(check_embedding_drift(reference_embeddings, current_embeddings))

    # Per-feature PSI + KS on first N dimensions
    n_features = min(reference_embeddings.shape[1], 20)
    for i in range(n_features):
        name = feature_names[i] if feature_names and i < len(feature_names) else f"dim_{i}"
        ref_col = reference_embeddings[:, i]
        cur_col = current_embeddings[:, i]
        results.append(check_psi(ref_col, cur_col, feature_name=name))
        results.append(check_ks(ref_col, cur_col, feature_name=name))

    # Prediction drift
    if reference_preds is not None and current_preds is not None:
        results.append(check_prediction_drift(reference_preds, current_preds))

    drifted = [r for r in results if r.drifted]
    critical = [r for r in results if r.severity == "critical"]

    report = {
        "n_checks": len(results),
        "n_drifted": len(drifted),
        "n_critical": len(critical),
        "overall_status": "critical" if critical else ("warning" if drifted else "healthy"),
        "checks": [
            {
                "feature": r.feature,
                "method": r.method,
                "statistic": r.statistic,
                "threshold": r.threshold,
                "drifted": r.drifted,
                "severity": r.severity,
                "details": r.details,
            }
            for r in results
        ],
    }
    return report


# ── CLI ────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SkinWatch drift detection")
    parser.add_argument("--reference", type=Path, required=True, help="Reference .npz file")
    parser.add_argument("--current", type=Path, required=True, help="Current .npz file")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "drift_report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    ref_data = np.load(args.reference)
    cur_data = np.load(args.current)

    ref_emb = ref_data["embeddings"]
    cur_emb = cur_data["embeddings"]
    ref_preds = ref_data.get("predictions")
    cur_preds = cur_data.get("predictions")

    report = run_drift_suite(ref_emb, cur_emb, ref_preds, cur_preds)

    status = report["overall_status"]
    n_drift = report["n_drifted"]
    n_crit = report["n_critical"]
    logger.info(
        "Drift check: status={} drifted={}/{} critical={}",
        status, n_drift, report["n_checks"], n_crit,
    )

    if status == "critical":
        logger.warning("CRITICAL drift detected — consider retraining or investigating data pipeline")
    elif status == "warning":
        logger.warning("Moderate drift detected — monitor closely")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"Drift report saved to {args.output}")


if __name__ == "__main__":
    main()
