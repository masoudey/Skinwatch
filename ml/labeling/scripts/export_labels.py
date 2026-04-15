"""Export labeled datasets to training-ready formats.

Converts raw annotation JSONL files into HuggingFace-compatible datasets,
with configurable train/val/test splits and optional stratification.

Supports export formats:
- HuggingFace ``datasets`` Arrow format
- JSONL (for fine-tuning LLMs)
- CSV (for spreadsheet review)

Usage::

    python -m ml.labeling.scripts.export_labels \
        --input ml/labeling/datasets/triage_labels.jsonl \
        --output-dir ml/labeling/exports/triage_v1 \
        --format hf \
        --val-ratio 0.15 --test-ratio 0.15
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

from loguru import logger

EXPORTS_DIR = Path(__file__).resolve().parents[1] / "exports"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load a JSONL file into a list of dicts."""
    samples = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def stratified_split(
    samples: list[dict],
    label_field: str = "label",
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[dict]]:
    """Split samples into train/val/test with stratification by label."""
    rng = random.Random(seed)

    by_label: dict[str, list[dict]] = {}
    for s in samples:
        lb = s.get(label_field, "__NONE__")
        by_label.setdefault(lb, []).append(s)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}

    for lb, group in by_label.items():
        rng.shuffle(group)
        n = len(group)
        n_test = max(1, int(n * test_ratio)) if n >= 3 else 0
        n_val = max(1, int(n * val_ratio)) if n >= 3 else 0
        n_train = n - n_val - n_test

        splits["test"].extend(group[:n_test])
        splits["val"].extend(group[n_test:n_test + n_val])
        splits["train"].extend(group[n_test + n_val:])

    # Shuffle each split
    for split in splits.values():
        rng.shuffle(split)

    return splits


def export_jsonl(samples: list[dict], path: Path) -> None:
    """Write samples as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    logger.info("Exported {} samples to {}", len(samples), path)


def export_csv(samples: list[dict], path: Path) -> None:
    """Write samples as CSV."""
    if not samples:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(samples[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for s in samples:
            # Flatten nested dicts for CSV
            row = {k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in s.items()}
            writer.writerow(row)
    logger.info("Exported {} samples to {}", len(samples), path)


def export_hf_dataset(splits: dict[str, list[dict]], output_dir: Path) -> None:
    """Export splits as a HuggingFace DatasetDict (Arrow format)."""
    try:
        from datasets import Dataset, DatasetDict
    except ImportError:
        logger.error("Install `datasets` package: pip install datasets")
        return

    ds_dict = {}
    for split_name, samples in splits.items():
        if samples:
            ds_dict[split_name] = Dataset.from_list(samples)

    dataset = DatasetDict(ds_dict)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output_dir))
    logger.info("Exported HuggingFace DatasetDict to {} ({})", output_dir, list(ds_dict.keys()))


def export_sft_format(
    samples: list[dict],
    path: Path,
    text_field: str = "text",
    label_field: str = "label",
    system_prompt: str = "You are SkinWatch, a dermatology triage assistant.",
) -> None:
    """Export in ChatML / SFT format for LLM fine-tuning.

    Each sample becomes a conversation: system → user (text) → assistant (label + reasoning).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for s in samples:
            text = s.get(text_field, "")
            label = s.get(label_field, "")
            reasoning = s.get("reasoning", f"Triage level: {label}")
            conversation = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text},
                    {"role": "assistant", "content": reasoning},
                ]
            }
            f.write(json.dumps(conversation, ensure_ascii=False) + "\n")
    logger.info("Exported {} SFT conversations to {}", len(samples), path)


def generate_split_stats(splits: dict[str, list[dict]], label_field: str = "label") -> dict:
    """Generate summary statistics for the exported splits."""
    stats = {}
    for split_name, samples in splits.items():
        from collections import Counter
        counts = Counter(s.get(label_field, "__NONE__") for s in samples)
        stats[split_name] = {"n_samples": len(samples), "label_counts": dict(counts.most_common())}
    return stats


# ── CLI ────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export SkinWatch labeled data")
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL file")
    parser.add_argument("--output-dir", type=Path, default=EXPORTS_DIR / "latest")
    parser.add_argument("--format", choices=["hf", "jsonl", "csv", "sft", "all"], default="all")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--label-field", default="label")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = load_jsonl(args.input)
    if not samples:
        print(f"No samples in {args.input}")
        return

    splits = stratified_split(
        samples,
        label_field=args.label_field,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    out = args.output_dir
    fmt = args.format

    if fmt in ("jsonl", "all"):
        for split_name, split_samples in splits.items():
            export_jsonl(split_samples, out / f"{split_name}.jsonl")

    if fmt in ("csv", "all"):
        for split_name, split_samples in splits.items():
            export_csv(split_samples, out / f"{split_name}.csv")

    if fmt in ("hf", "all"):
        export_hf_dataset(splits, out / "hf_dataset")

    if fmt in ("sft", "all"):
        export_sft_format(
            splits.get("train", []),
            out / "sft_train.jsonl",
            text_field=args.text_field,
            label_field=args.label_field,
        )

    stats = generate_split_stats(splits, args.label_field)
    stats_path = out / "split_stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2))

    print(f"\nExported {len(samples)} samples → {out}")
    for split_name, split_stats in stats.items():
        print(f"  {split_name}: {split_stats['n_samples']} samples")
    print(f"Formats: {fmt}")


if __name__ == "__main__":
    main()
