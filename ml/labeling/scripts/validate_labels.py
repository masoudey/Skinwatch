"""Validate label quality and detect annotation issues.

Checks for:
- Class imbalance and under-represented labels
- Duplicate / near-duplicate samples
- Label-text mismatches (high-confidence model disagrees with label)
- Missing or malformed fields
- Inter-annotator agreement estimation (when multiple annotators)

Usage::

    python -m ml.labeling.scripts.validate_labels \
        --dataset ml/labeling/datasets/triage_labels.jsonl \
        --output ml/labeling/reports/validation_report.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"

REQUIRED_FIELDS = {"text", "label"}
IMBALANCE_RATIO_THRESHOLD = 10.0  # max / min class count
MIN_CLASS_SAMPLES = 5


# ── Checks ─────────────────────────────────────────────────────────────


def check_missing_fields(
    samples: list[dict], required: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Find samples with missing or empty required fields."""
    required = required or REQUIRED_FIELDS
    issues = []
    for i, s in enumerate(samples):
        missing = [f for f in required if not s.get(f)]
        if missing:
            issues.append({"index": i, "missing_fields": missing})
    return issues


def check_class_distribution(
    samples: list[dict], label_field: str = "label",
) -> dict[str, Any]:
    """Analyze class distribution and flag imbalance."""
    counts = Counter(s.get(label_field, "__NONE__") for s in samples)
    total = sum(counts.values())
    sorted_counts = counts.most_common()

    if len(sorted_counts) < 2:
        return {"n_classes": len(sorted_counts), "counts": dict(sorted_counts), "imbalanced": False}

    max_count = sorted_counts[0][1]
    min_count = sorted_counts[-1][1]
    ratio = max_count / max(min_count, 1)

    under_represented = [
        {"label": lb, "count": c}
        for lb, c in sorted_counts
        if c < MIN_CLASS_SAMPLES
    ]

    return {
        "n_classes": len(sorted_counts),
        "total_samples": total,
        "counts": dict(sorted_counts),
        "max_min_ratio": round(ratio, 2),
        "imbalanced": ratio > IMBALANCE_RATIO_THRESHOLD,
        "under_represented": under_represented,
        "entropy": round(_entropy(counts), 4),
    }


def _entropy(counts: Counter) -> float:
    """Shannon entropy of a distribution (higher = more balanced)."""
    total = sum(counts.values())
    if total == 0:
        return 0.0
    probs = [c / total for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs if p > 0)


def check_duplicates(
    samples: list[dict], text_field: str = "text",
) -> list[dict[str, Any]]:
    """Find exact duplicate texts."""
    seen: dict[str, list[int]] = {}
    for i, s in enumerate(samples):
        text = (s.get(text_field) or "").strip().lower()
        if text:
            seen.setdefault(text, []).append(i)
    return [
        {"text": text[:200], "indices": indices, "count": len(indices)}
        for text, indices in seen.items()
        if len(indices) > 1
    ]


def check_label_text_mismatch(
    samples: list[dict],
    text_field: str = "text",
    label_field: str = "label",
) -> list[dict[str, Any]]:
    """Use a simple heuristic to flag potentially mislabeled samples.

    Checks if triage-level keywords strongly contradict the assigned label.
    """
    triage_keywords = {
        "EMERGENCY": {"emergency", "911", "unconscious", "not breathing", "chest pain", "seizure"},
        "URGENT_TODAY": {"urgent", "spreading fast", "high fever", "severe pain", "swelling rapidly"},
        "GP_24_72H": {"appointment", "few days", "mild", "slowly"},
        "HOME_CARE": {"home care", "self-care", "minor", "moisturizer", "over-the-counter"},
    }

    issues = []
    for i, s in enumerate(samples):
        text = (s.get(text_field) or "").lower()
        label = s.get(label_field, "")
        if not text or not label:
            continue

        for expected_label, keywords in triage_keywords.items():
            if expected_label == label:
                continue
            matches = [kw for kw in keywords if kw in text]
            if len(matches) >= 2:
                issues.append({
                    "index": i,
                    "assigned_label": label,
                    "suggested_label": expected_label,
                    "matched_keywords": matches,
                    "text_preview": text[:150],
                })
    return issues


def check_inter_annotator_agreement(
    samples: list[dict],
    annotator_field: str = "annotators",
) -> dict[str, Any] | None:
    """Estimate inter-annotator agreement (Cohen's kappa for 2 annotators).

    Expects each sample to have an 'annotators' field like:
    {"annotator_1": "EMERGENCY", "annotator_2": "URGENT_TODAY"}
    """
    pairs = []
    for s in samples:
        anns = s.get(annotator_field)
        if not isinstance(anns, dict) or len(anns) < 2:
            continue
        values = list(anns.values())
        pairs.append((values[0], values[1]))

    if len(pairs) < 10:
        return None

    labels_1, labels_2 = zip(*pairs)
    all_labels = sorted(set(labels_1) | set(labels_2))
    n = len(pairs)

    # Observed agreement
    agree = sum(1 for a, b in pairs if a == b)
    p_o = agree / n

    # Expected agreement by chance
    p_e = sum(
        (labels_1.count(lb) / n) * (labels_2.count(lb) / n)
        for lb in all_labels
    )

    kappa = (p_o - p_e) / max(1 - p_e, 1e-6)

    return {
        "n_pairs": n,
        "observed_agreement": round(p_o, 4),
        "expected_agreement": round(p_e, 4),
        "cohens_kappa": round(kappa, 4),
        "interpretation": (
            "excellent" if kappa > 0.80 else
            "good" if kappa > 0.60 else
            "moderate" if kappa > 0.40 else
            "fair" if kappa > 0.20 else
            "poor"
        ),
    }


# ── Full validation ───────────────────────────────────────────────────


def validate_dataset(
    samples: list[dict],
    text_field: str = "text",
    label_field: str = "label",
) -> dict[str, Any]:
    """Run all validation checks on a labeled dataset."""
    missing = check_missing_fields(samples, {text_field, label_field})
    distribution = check_class_distribution(samples, label_field)
    duplicates = check_duplicates(samples, text_field)
    mismatches = check_label_text_mismatch(samples, text_field, label_field)
    agreement = check_inter_annotator_agreement(samples)

    n_issues = len(missing) + len(duplicates) + len(mismatches)
    if distribution.get("imbalanced"):
        n_issues += 1

    return {
        "n_samples": len(samples),
        "n_issues": n_issues,
        "status": "clean" if n_issues == 0 else "issues_found",
        "missing_fields": {"count": len(missing), "samples": missing[:20]},
        "class_distribution": distribution,
        "duplicates": {"count": len(duplicates), "groups": duplicates[:20]},
        "label_text_mismatches": {"count": len(mismatches), "samples": mismatches[:20]},
        "inter_annotator_agreement": agreement,
    }


# ── CLI ────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate SkinWatch label quality")
    parser.add_argument("--dataset", type=Path, required=True, help="JSONL dataset file")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--label-field", default="label")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "validation_report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    samples: list[dict] = []
    with args.dataset.open() as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))

    if not samples:
        print(f"No samples in {args.dataset}")
        return

    report = validate_dataset(samples, args.text_field, args.label_field)

    print(f"\nLabel validation — {report['n_samples']} samples")
    print(f"Status: {report['status']} ({report['n_issues']} issues)")
    dist = report["class_distribution"]
    print(f"Classes: {dist['n_classes']}  Imbalanced: {dist.get('imbalanced')}")
    print(f"Duplicates: {report['duplicates']['count']}")
    print(f"Potential mislabels: {report['label_text_mismatches']['count']}")
    if report["inter_annotator_agreement"]:
        iaa = report["inter_annotator_agreement"]
        print(f"Inter-annotator kappa: {iaa['cohens_kappa']} ({iaa['interpretation']})")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
