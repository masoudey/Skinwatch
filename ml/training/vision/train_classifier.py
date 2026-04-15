"""Train a vision classifier (ResNet/ConvNeXt/ViT) on dermatology datasets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Image, load_dataset
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    DefaultDataCollator,
    Trainer,
    TrainingArguments,
)

from ml.training.hardware import configure_torch
from ml.training.hf_compat import build_training_args

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "models" / "vision" / "classifier"


@dataclass(frozen=True)
class VisionDatasetSpec:
    hf_id: str
    image_column: str
    label_column: str
    local_path: str | None = None


DATASETS: dict[str, VisionDatasetSpec] = {
    "ham10000": VisionDatasetSpec(
        hf_id="kuchikihater/HAM10000",
        image_column="image",
        label_column="label",
        local_path=str(Path(__file__).resolve().parents[2] / "data" / "raw" / "images" / "dermatology" / "ham10000"),
    ),
    "isic2019": VisionDatasetSpec(
        hf_id="isic2019",
        image_column="image",
        label_column="diagnosis",
    ),
}

MODEL_PRESETS = {
    "resnet18": "microsoft/resnet-18",
    "resnet50": "microsoft/resnet-50",
    "convnext_tiny": "facebook/convnext-tiny-224",
    "vit_base": "google/vit-base-patch16-224",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dermatology classifier training")
    parser.add_argument("--dataset", choices=sorted(DATASETS.keys()), default="ham10000")
    parser.add_argument("--model", choices=sorted(MODEL_PRESETS.keys()), default="convnext_tiny")
    parser.add_argument("--split", default="train")
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--output", default=str(ARTIFACTS_DIR))
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    return parser.parse_args()


def _load_from_local(spec: VisionDatasetSpec, split: str):
    if not spec.local_path:
        return None
    local_path = Path(spec.local_path)
    parquet_dir = local_path / "data"
    if local_path.exists() and parquet_dir.exists() and split == "train":
        return load_dataset(
            "parquet",
            data_files=str(parquet_dir / "train-*.parquet"),
            split="train",
        )
    return None


def load_data(spec: VisionDatasetSpec, split: str, max_samples: int, val_split: float):
    dataset = _load_from_local(spec, split) or load_dataset(spec.hf_id, split=split)
    dataset = dataset.cast_column(spec.image_column, Image())
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    if split == "train" and val_split:
        split_ds = dataset.train_test_split(test_size=val_split, seed=42)
        return split_ds["train"], split_ds["test"]
    return dataset, None


def resolve_labels(dataset, label_column: str):
    label_feature = dataset.features.get(label_column)
    label_names = None
    if hasattr(label_feature, "names"):
        label_names = list(label_feature.names)

    if label_names:
        label2id = {name: idx for idx, name in enumerate(label_names)}
        id2label = {idx: name for name, idx in label2id.items()}
        return label2id, id2label, dataset

    values = dataset[label_column]
    if values and isinstance(values[0], str):
        label_names = sorted(set(values))
        label2id = {name: idx for idx, name in enumerate(label_names)}
        id2label = {idx: name for name, idx in label2id.items()}

        def encode(example: dict[str, Any]):
            example[label_column] = label2id.get(example[label_column], 0)
            return example

        dataset = dataset.map(encode)
        return label2id, id2label, dataset

    uniq = sorted(set(values)) if values else [0]
    label2id = {str(v): int(v) for v in uniq}
    id2label = {int(v): str(v) for v in uniq}
    return label2id, id2label, dataset


def main() -> None:
    args = parse_args()
    torch_cfg = configure_torch(args.device, args.dtype)

    spec = DATASETS[args.dataset]
    train_ds, eval_ds = load_data(spec, args.split, args.max_samples, args.val_split)

    label2id, id2label, train_ds = resolve_labels(train_ds, spec.label_column)
    if eval_ds is not None:
        _, _, eval_ds = resolve_labels(eval_ds, spec.label_column)

    model_id = MODEL_PRESETS[args.model]
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForImageClassification.from_pretrained(
        model_id,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
        torch_dtype=torch_cfg.dtype,
    )
    model.to(torch_cfg.device)

    def transform(example: dict[str, Any]) -> dict[str, Any]:
        image = example[spec.image_column]
        if hasattr(image, "convert"):
            image = image.convert("RGB")
        proc = processor(images=image, return_tensors="pt")
        return {
            "pixel_values": proc["pixel_values"][0],
            "labels": int(example[spec.label_column]),
        }

    train_ds.set_transform(transform)
    if eval_ds is not None:
        eval_ds.set_transform(transform)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": float((preds == labels).mean())}

    from ml.training.experiment_tracking import ExperimentTracker

    tracker = ExperimentTracker(
        experiment="skinwatch-vision",
        run_name=f"vision-{args.model}-{args.dataset}",
        tags={"modality": "vision", "architecture": args.model, "dataset": args.dataset},
    )
    tracker.__enter__()
    tracker.log_params({
        "model": args.model, "dataset": args.dataset, "epochs": args.epochs,
        "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "num_classes": len(label2id),
    })

    eval_strategy = "epoch" if eval_ds is not None else "no"
    training_args = build_training_args(TrainingArguments,
        output_dir=args.output,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        fp16=torch_cfg.fp16,
        bf16=torch_cfg.bf16,
        logging_steps=10,
        evaluation_strategy=eval_strategy,
        save_strategy=eval_strategy,
        load_best_model_at_end=eval_ds is not None,
        metric_for_best_model="accuracy",
        remove_unused_columns=False,
        report_to=tracker.get_report_to(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DefaultDataCollator(),
        compute_metrics=compute_metrics if eval_ds is not None else None,
    )
    trainer.train()

    Path(args.output).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    processor.save_pretrained(args.output)
    tracker.log_artifacts(args.output, artifact_path="model")
    tracker.register_model(args.output, name="skinwatch-vision-classifier", stage="Staging")
    tracker.__exit__(None, None, None)


if __name__ == "__main__":
    main()
