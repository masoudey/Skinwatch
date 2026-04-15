"""Evaluate vision classifiers on dermatology datasets.

Computes per-class precision/recall/F1, confusion matrix, AUC-ROC, and
a **Fitzpatrick skin-type bias audit** to measure fairness across skin
tones — critical for dermatology AI.

Usage::

    python -m ml.evaluation.vision_eval \\
        --model-path ml/models/vision/classifier \\
        --dataset ham10000 \\
        --output ml/evaluation/reports/vision_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.training.hardware import configure_torch

ARTIFACTS_DIR = Path(__file__).resolve().parent / "reports"

# Fitzpatrick skin-type groups for bias audit.
FITZPATRICK_GROUPS = {
    "light": [1, 2],      # Types I-II
    "medium": [3, 4],     # Types III-IV
    "dark": [5, 6],       # Types V-VI
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SkinWatch vision classifier")
    parser.add_argument("--model-path", type=Path, required=True, help="Path to HF checkpoint")
    parser.add_argument("--dataset", choices=["ham10000", "isic2019"], default="ham10000")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--output", type=Path, default=ARTIFACTS_DIR / "vision_report.json")
    parser.add_argument(
        "--fitzpatrick-column", type=str, default=None,
        help="Column name containing Fitzpatrick skin type (1-6) for bias audit",
    )
    return parser.parse_args()


def load_eval_dataset(dataset_name: str, split: str, max_samples: int):
    from datasets import Image, load_dataset
    from ml.training.vision.train_classifier import DATASETS

    spec = DATASETS[dataset_name]
    ds = load_dataset(spec.hf_id, split=split)
    ds = ds.cast_column(spec.image_column, Image())
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds, spec


def predict_batch(images, model, processor, device, batch_size=16):
    import torch

    all_logits = []
    model.eval()
    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size]
        pil_batch = [img.convert("RGB") if hasattr(img, "convert") else img for img in batch]
        inputs = processor(images=pil_batch, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        all_logits.append(outputs.logits.cpu().numpy())

    logits = np.concatenate(all_logits, axis=0)
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs = exp / exp.sum(axis=-1, keepdims=True)
    return logits, probs


def compute_metrics(y_true, y_pred, probs, label_names):
    report = classification_report(
        y_true, y_pred, target_names=label_names, digits=4, output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred).tolist()

    result: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {},
        "confusion_matrix": cm,
    }

    for label in label_names:
        if label in report:
            result["per_class"][label] = {
                "precision": report[label]["precision"],
                "recall": report[label]["recall"],
                "f1": report[label]["f1-score"],
                "support": report[label]["support"],
            }

    try:
        if len(label_names) > 2 and probs.shape[1] == len(label_names):
            from sklearn.preprocessing import label_binarize
            y_bin = label_binarize(y_true, classes=list(range(len(label_names))))
            result["macro_auc_roc"] = float(
                roc_auc_score(y_bin, probs, average="macro", multi_class="ovr")
            )
        elif len(label_names) == 2:
            result["auc_roc"] = float(roc_auc_score(y_true, probs[:, 1]))
    except ValueError as exc:
        logger.warning("AUC-ROC computation failed: {}", exc)

    return result


def fitzpatrick_bias_audit(y_true, y_pred, skin_types, label_names):
    """Measure performance disparities across Fitzpatrick skin-type groups."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    skin_types = np.array(skin_types)

    audit: dict[str, Any] = {"groups": {}, "disparity": {}}
    group_accs, group_f1s = [], []

    for group_name, types in FITZPATRICK_GROUPS.items():
        mask = np.isin(skin_types, types)
        if mask.sum() == 0:
            audit["groups"][group_name] = {"n_samples": 0, "accuracy": None, "f1": None}
            continue

        acc = float(accuracy_score(y_true[mask], y_pred[mask]))
        f1 = float(f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0))
        group_accs.append(acc)
        group_f1s.append(f1)
        audit["groups"][group_name] = {
            "n_samples": int(mask.sum()), "accuracy": round(acc, 4), "f1": round(f1, 4),
        }

    if len(group_accs) >= 2:
        audit["disparity"]["accuracy_gap"] = round(max(group_accs) - min(group_accs), 4)
        audit["disparity"]["f1_gap"] = round(max(group_f1s) - min(group_f1s), 4)
        audit["disparity"]["fair"] = audit["disparity"]["accuracy_gap"] < 0.10

    return audit


def main() -> None:
    args = parse_args()
    torch_cfg = configure_torch(args.device, args.dtype)

    from transformers import AutoImageProcessor, AutoModelForImageClassification
    processor = AutoImageProcessor.from_pretrained(str(args.model_path))
    model = AutoModelForImageClassification.from_pretrained(
        str(args.model_path), torch_dtype=torch_cfg.dtype,
    )
    model.to(torch_cfg.device)

    ds, spec = load_eval_dataset(args.dataset, args.split, args.max_samples)
    from ml.training.vision.train_classifier import resolve_labels
    label2id, id2label, ds = resolve_labels(ds, spec.label_column)
    label_names = [id2label[i] for i in sorted(id2label.keys())]

    images = [row[spec.image_column] for row in ds]
    y_true = np.array([row[spec.label_column] for row in ds])
    _, probs = predict_batch(images, model, processor, torch_cfg.device, args.batch_size)
    y_pred = np.argmax(probs, axis=-1)

    result = compute_metrics(y_true, y_pred, probs, label_names)
    result.update({"dataset": args.dataset, "split": args.split, "n_samples": len(y_true)})

    if args.fitzpatrick_column and args.fitzpatrick_column in ds.column_names:
        skin_types = [row[args.fitzpatrick_column] for row in ds]
        result["fitzpatrick_bias_audit"] = fitzpatrick_bias_audit(y_true, y_pred, skin_types, label_names)

    print(f"\nVision eval – {args.dataset} ({args.split}), n={len(y_true)}")
    print(f"Accuracy: {result['accuracy']:.4f}  Macro F1: {result['macro_f1']:.4f}")
    for cls, m in result["per_class"].items():
        print(f"  {cls}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} (n={m['support']})")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
