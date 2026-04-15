"""Fine-tune a text classifier for SkinWatch intents."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import numpy as np
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from ml.training.hardware import configure_torch
from ml.training.hf_compat import build_training_args
from . import nlu_data

DEFAULT_MODEL = "distilbert-base-uncased"
ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "models" / "nlu" / "intent"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SkinWatch intent classifier")
    parser.add_argument("--dataset", type=Path, required=True, help="JSONL with tokens,tags,intent")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--eval-test", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def tokenize_texts(tokenizer, ds: Dataset, label2id: Dict[str, int]) -> Dataset:
    def _tokenize(batch: Dict[str, Any]) -> Dict[str, Any]:
        enc = tokenizer(batch["text"], truncation=True, max_length=96)
        enc["labels"] = label2id[batch["intent"]]
        return enc

    return ds.map(_tokenize, remove_columns=ds.column_names)


def compute_accuracy(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = (preds == labels).astype(np.float32).mean().item()
    return {"accuracy": acc}


def main() -> None:
    args = parse_args()
    torch_cfg = configure_torch(args.device, args.dtype)

    from ml.training.experiment_tracking import ExperimentTracker

    tracker = ExperimentTracker(
        experiment="skinwatch-intent",
        run_name=f"intent-{args.model.split('/')[-1]}",
        tags={"modality": "nlu", "task": "intent"},
    )
    tracker.__enter__()
    tracker.log_params({
        "model": args.model, "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "seed": args.seed,
    })

    ds = nlu_data.load_and_clean(args.dataset)
    train_ds, val_ds, test_ds = nlu_data.train_val_test_split(ds, seed=args.seed)
    label2id, id2label = nlu_data.intent_label_maps(ds)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenized_train = tokenize_texts(tokenizer, train_ds, label2id)
    tokenized_val = tokenize_texts(tokenizer, val_ds, label2id)
    tokenized_test = tokenize_texts(tokenizer, test_ds, label2id)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(label2id), id2label=id2label, label2id=label2id
    )

    training_args = build_training_args(TrainingArguments,
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=25,
        report_to=tracker.get_report_to(),
        seed=args.seed,
        fp16=torch_cfg.fp16,
        bf16=torch_cfg.bf16,
        no_cuda=torch_cfg.device.type == "cpu",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        compute_metrics=compute_accuracy,
    )
    trainer.train()
    if args.eval_test:
        test_metrics = trainer.evaluate(eval_dataset=tokenized_test, metric_key_prefix="test")
        if "test_accuracy" in test_metrics:
            tracker.log_metrics({"test_accuracy": test_metrics["test_accuracy"]})
            print(f"Test accuracy: {test_metrics['test_accuracy']:.4f}")
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    (args.output / "label2id.json").write_text(str(label2id))
    tracker.log_artifacts(args.output, artifact_path="model")
    tracker.register_model(args.output, name="skinwatch-intent-classifier", stage="Staging")
    tracker.__exit__(None, None, None)
    print(f"Saved intent classifier to {args.output}")


if __name__ == "__main__":
    main()
