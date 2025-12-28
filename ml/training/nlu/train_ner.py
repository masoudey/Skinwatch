"""Fine-tune a token-level entity tagger for SkinWatch NLU."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import numpy as np

from datasets import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

from ml.training.hardware import configure_torch
from ml.training.hf_compat import build_training_args
from . import nlu_data

DEFAULT_MODEL = "distilbert-base-uncased"
ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "models" / "nlu" / "ner"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SkinWatch entity tagger")
    parser.add_argument("--dataset", type=Path, required=True, help="JSONL with tokens,tags,intent")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--eval-test", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def tokenize_tags(tokenizer, ds: Dataset, tag2id: Dict[str, int]) -> Dataset:
    def _encode(batch: Dict[str, Any]) -> Dict[str, Any]:
        encoding = tokenizer(
            batch["tokens"],
            is_split_into_words=True,
            truncation=True,
            padding="max_length",
            max_length=96,
        )
        word_ids = encoding.word_ids()
        labels = []
        for word_id in word_ids:
            if word_id is None:
                labels.append(-100)
            else:
                labels.append(tag2id[batch["tags"][word_id]])
        encoding["labels"] = labels
        return encoding

    return ds.map(_encode, remove_columns=ds.column_names)


def compute_token_accuracy(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    labels = np.array(labels)
    mask = labels != -100
    if mask.sum() == 0:
        return {"accuracy": 0.0}
    acc = (preds[mask] == labels[mask]).mean().item()
    return {"accuracy": float(acc)}


def main() -> None:
    args = parse_args()
    torch_cfg = configure_torch(args.device, args.dtype)

    ds = nlu_data.load_and_clean(args.dataset)
    train_ds, val_ds, test_ds = nlu_data.train_val_test_split(ds, seed=args.seed)
    tag2id, id2tag = nlu_data.tag_label_maps(ds)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenized_train = tokenize_tags(tokenizer, train_ds, tag2id)
    tokenized_val = tokenize_tags(tokenizer, val_ds, tag2id)
    tokenized_test = tokenize_tags(tokenizer, test_ds, tag2id)

    model = AutoModelForTokenClassification.from_pretrained(
        args.model,
        num_labels=len(tag2id),
        id2label=id2tag,
        label2id=tag2id,
    )

    data_collator = DataCollatorForTokenClassification(tokenizer)

    training_args = build_training_args(TrainingArguments,
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=25,
        report_to="none",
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
        data_collator=data_collator,
        tokenizer=tokenizer,
        compute_metrics=compute_token_accuracy,
    )
    trainer.train()
    if args.eval_test:
        test_metrics = trainer.evaluate(eval_dataset=tokenized_test, metric_key_prefix="test")
        if "test_accuracy" in test_metrics:
            print(f"Test token accuracy: {test_metrics["test_accuracy"]:.4f}")
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    (args.output / "id2tag.txt").write_text("\n".join(id2tag.values()))
    print(f"Saved entity tagger to {args.output}")


if __name__ == "__main__":
    main()
