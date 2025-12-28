"""Evaluate NLU intent + NER models and run sample predictions."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer, pipeline

from ml.training.hardware import configure_torch
from ml.training.nlu import nlu_data

try:  # optional
    from seqeval.metrics import classification_report as seqeval_report
    from seqeval.metrics import f1_score as seq_f1
    from seqeval.metrics import precision_score as seq_precision
    from seqeval.metrics import recall_score as seq_recall
except Exception:  # pragma: no cover
    seqeval_report = None
    seq_f1 = None
    seq_precision = None
    seq_recall = None

MAX_SEQ_LEN = 96


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SkinWatch NLU models")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("ml/data/processed/nlu/intent_ner.jsonl"),
        help="JSONL with tokens,tags,intent",
    )
    parser.add_argument("--intent-model", type=Path, default=Path("ml/models/nlu/intent"))
    parser.add_argument("--ner-model", type=Path, default=Path("ml/models/nlu/ner"))
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument(
        "--sample-text",
        action="append",
        default=[],
        help="Text to run through intent+NER (repeatable)",
    )
    parser.add_argument("--show-confusion", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def _select_split(ds, split: str, seed: int):
    if split == "all":
        return ds
    train_ds, val_ds, test_ds = nlu_data.train_val_test_split(ds, seed=seed)
    return {"train": train_ds, "val": val_ds, "test": test_ds}[split]


def _predict_intents(ds, model, tokenizer, device):
    y_true = []
    y_pred = []
    model.eval()
    for rec in ds:
        text = rec["text"]
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LEN)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
        pred_id = int(torch.argmax(logits, dim=-1).item())
        label = model.config.id2label.get(pred_id, str(pred_id))
        y_true.append(rec["intent"])
        y_pred.append(label)
    return y_true, y_pred


def _align_ner_predictions(tokens, gold_tags, pred_ids, id2label, word_ids):
    aligned_pred = []
    aligned_gold = []
    used = set()
    for idx, word_id in enumerate(word_ids):
        if word_id is None or word_id in used:
            continue
        used.add(word_id)
        aligned_pred.append(id2label.get(int(pred_ids[idx]), "O"))
        aligned_gold.append(gold_tags[word_id])
    return aligned_pred, aligned_gold


def _predict_ner(ds, model, tokenizer, device):
    y_true = []
    y_pred = []
    id2label = model.config.id2label
    model.eval()
    for rec in ds:
        tokens = rec["tokens"]
        gold_tags = rec["tags"]
        encoding = tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=MAX_SEQ_LEN,
            return_tensors="pt",
        )
        word_ids = encoding.word_ids(0)
        encoding = {k: v.to(device) for k, v in encoding.items()}
        with torch.no_grad():
            logits = model(**encoding).logits
        pred_ids = torch.argmax(logits, dim=-1).squeeze(0).cpu().numpy().tolist()
        pred_tags, gold_tags_aligned = _align_ner_predictions(tokens, gold_tags, pred_ids, id2label, word_ids)
        y_pred.append(pred_tags)
        y_true.append(gold_tags_aligned)
    return y_true, y_pred


def _print_intent_report(y_true, y_pred, show_confusion: bool):
    print("\nIntent metrics")
    print("Accuracy:", round(accuracy_score(y_true, y_pred), 4))
    print(classification_report(y_true, y_pred, digits=4, zero_division=0))
    if show_confusion:
        labels = sorted(set(y_true))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        print("Confusion matrix (rows=true, cols=pred):")
        print(labels)
        print(cm)


def _print_ner_report(y_true, y_pred):
    print("\nNER metrics")
    if seqeval_report is None:
        # Fallback token accuracy
        total = 0
        correct = 0
        for gt, pr in zip(y_true, y_pred):
            for g, p in zip(gt, pr):
                total += 1
                if g == p:
                    correct += 1
        acc = correct / total if total else 0.0
        print(f"Token accuracy: {acc:.4f}")
        print("Install seqeval for entity-level precision/recall/F1.")
        return
    print("Precision:", round(seq_precision(y_true, y_pred), 4))
    print("Recall:", round(seq_recall(y_true, y_pred), 4))
    print("F1:", round(seq_f1(y_true, y_pred), 4))
    print(seqeval_report(y_true, y_pred, digits=4))


def merge_wordpiece_entities(outputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for item in outputs:
        word = item.get("word") or ""
        group = item.get("entity_group") or item.get("entity") or ""
        start = item.get("start")
        end = item.get("end")
        score = float(item.get("score", 0.0))
        if not merged:
            merged.append({"entity_group": group, "word": word, "start": start, "end": end, "score": score})
            continue
        prev = merged[-1]
        prev_group = prev.get("entity_group")
        prev_end = prev.get("end")
        if group == prev_group and start is not None and prev_end is not None and start <= prev_end + 1:
            piece = word
            if piece.startswith("##"):
                piece = piece[2:]
                joiner = ""
            else:
                joiner = " "
            prev["word"] = (prev.get("word") or "") + joiner + piece
            prev["end"] = end
            prev_score = float(prev.get("score", 0.0))
            prev["score"] = (prev_score + score) / 2.0
        else:
            merged.append({"entity_group": group, "word": word, "start": start, "end": end, "score": score})
    return merged


def _run_samples(texts: list[str], intent_model, intent_tokenizer, ner_model, ner_tokenizer, device):
    if not texts:
        texts = ["I have an itchy rash on my arm for 3 days and used hydrocortisone."]
    intent_pipe = pipeline("text-classification", model=intent_model, tokenizer=intent_tokenizer)
    ner_pipe = pipeline(
        "token-classification",
        model=ner_model,
        tokenizer=ner_tokenizer,
        aggregation_strategy="simple",
    )
    for text in texts:
        print("\nSample:", text)
        intent_out = intent_pipe(text)
        print("Intent:", intent_out)
        ner_out = merge_wordpiece_entities(ner_pipe(text))
        print("Entities:", ner_out)


def main() -> None:
    args = parse_args()
    torch_cfg = configure_torch(args.device, args.dtype)

    ds = nlu_data.load_and_clean(args.dataset)
    eval_ds = _select_split(ds, args.split, args.seed)
    if args.max_samples:
        eval_ds = eval_ds.select(range(min(args.max_samples, len(eval_ds))))

    intent_tokenizer = AutoTokenizer.from_pretrained(args.intent_model)
    intent_model = AutoModelForSequenceClassification.from_pretrained(args.intent_model)
    intent_model.to(torch_cfg.device)

    ner_tokenizer = AutoTokenizer.from_pretrained(args.ner_model)
    ner_model = AutoModelForTokenClassification.from_pretrained(args.ner_model)
    ner_model.to(torch_cfg.device)

    y_true_intent, y_pred_intent = _predict_intents(eval_ds, intent_model, intent_tokenizer, torch_cfg.device)
    _print_intent_report(y_true_intent, y_pred_intent, args.show_confusion)

    y_true_ner, y_pred_ner = _predict_ner(eval_ds, ner_model, ner_tokenizer, torch_cfg.device)
    _print_ner_report(y_true_ner, y_pred_ner)

    _run_samples(args.sample_text, intent_model, intent_tokenizer, ner_model, ner_tokenizer, torch_cfg.device)


if __name__ == "__main__":
    main()
