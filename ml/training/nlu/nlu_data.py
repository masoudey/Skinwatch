"""Shared preprocessing, validation, and splitting utilities for NLU (intent + entities)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Tuple

import datasets
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

ALLOWED_INTENTS = {
    "triage",
    "medication_update",
    "symptom_log",
    "reminder_update",
    "upload_media",
    "careplan_question",
    "contact_caregiver",
    "device_support",
    "other",
}

ALLOWED_TAGS = {
    "O",
    "B-symptom",
    "I-symptom",
    "B-duration",
    "I-duration",
    "B-onset_date",
    "I-onset_date",
    "B-severity",
    "I-severity",
    "B-body_location",
    "I-body_location",
    "B-medication_name",
    "I-medication_name",
    "B-med_class",
    "I-med_class",
    "B-dose",
    "I-dose",
    "B-frequency",
    "I-frequency",
    "B-last_intake",
    "I-last_intake",
    "B-vital_type",
    "I-vital_type",
    "B-value",
    "I-value",
    "B-reminder_type",
    "I-reminder_type",
    "B-time_pref",
    "I-time_pref",
    "B-escalation_signal",
    "I-escalation_signal",
}

DEFAULT_MAX_TOKENS = 96
DEFAULT_MIN_TOKENS = 1
DEFAULT_LOWERCASE = True


def _normalize_tokens_and_tags(
    tokens: Iterable[str],
    tags: Iterable[str],
    lowercase: bool,
) -> tuple[list[str], list[str]]:
    cleaned_tokens: list[str] = []
    cleaned_tags: list[str] = []
    for tok, tag in zip(tokens, tags):
        tok = str(tok).strip()
        if not tok:
            continue
        if lowercase:
            tok = tok.lower()
        cleaned_tokens.append(tok)
        cleaned_tags.append(tag)
    return cleaned_tokens, cleaned_tags


def _normalize_text(tokens: list[str]) -> str:
    return " ".join(tokens).strip()


def _entities_from_tags(tokens: list[str], tags: list[str]) -> dict[str, list[str]]:
    entities: dict[str, list[str]] = {}
    current_label: str | None = None
    start: int | None = None
    for idx, tag in enumerate(tags + ["O"]):
        if tag.startswith("B-"):
            if current_label is not None and start is not None:
                entities.setdefault(current_label, []).append(" ".join(tokens[start:idx]))
            current_label = tag[2:]
            start = idx
        elif tag.startswith("I-") and current_label == tag[2:]:
            continue
        else:
            if current_label is not None and start is not None:
                entities.setdefault(current_label, []).append(" ".join(tokens[start:idx]))
            current_label = None
            start = None
    return entities


def validate_and_clean(
    record: dict[str, Any],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    min_tokens: int = DEFAULT_MIN_TOKENS,
    lowercase: bool = DEFAULT_LOWERCASE,
) -> dict[str, Any] | None:
    raw_tokens = record.get("tokens") or []
    raw_tags = record.get("tags") or []
    intent = (record.get("intent") or "").strip()
    if not raw_tokens or not raw_tags or not intent:
        return None
    if len(raw_tokens) != len(raw_tags):
        return None
    tokens, tags = _normalize_tokens_and_tags(raw_tokens, raw_tags, lowercase)
    if not tokens or len(tokens) < min_tokens:
        return None
    if max_tokens and len(tokens) > max_tokens:
        tokens = tokens[:max_tokens]
        tags = tags[:max_tokens]
    if intent not in ALLOWED_INTENTS:
        return None
    if any(tag not in ALLOWED_TAGS for tag in tags):
        return None
    text = _normalize_text(tokens)
    entities = _entities_from_tags(tokens, tags)
    cleaned = {
        "tokens": tokens,
        "tags": tags,
        "intent": intent,
        "text": text,
        "entities": entities,
    }
    source = record.get("source")
    if source:
        cleaned["source"] = source
    return cleaned


def load_and_clean(
    path: Path,
    *,
    dedupe: bool = True,
    dedupe_text: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    min_tokens: int = DEFAULT_MIN_TOKENS,
    lowercase: bool = DEFAULT_LOWERCASE,
) -> datasets.Dataset:
    raw = datasets.load_dataset("json", data_files=str(path), split="train")
    cleaned = []
    seen: set[tuple] = set()
    seen_texts: set[str] = set()
    for rec in raw:
        fixed = validate_and_clean(rec, max_tokens=max_tokens, min_tokens=min_tokens, lowercase=lowercase)
        if fixed:
            key = (tuple(fixed["tokens"]), tuple(fixed["tags"]), fixed["intent"])
            if dedupe and key in seen:
                continue
            if dedupe_text and fixed["text"] in seen_texts:
                continue
            seen.add(key)
            seen_texts.add(fixed["text"])
            cleaned.append(fixed)
    return datasets.Dataset.from_list(cleaned)


def _stratified_split(X: np.ndarray, y: np.ndarray, test_size: float, seed: int):
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(X, y))
    return train_idx, test_idx


def train_val_test_split(ds: datasets.Dataset, val_size: float = 0.15, test_size: float = 0.15, seed: int = 42):
    intents = np.array(ds["intent"])
    X = np.arange(len(ds))
    train_idx, test_idx = _stratified_split(X, intents, test_size, seed)
    train_ds = ds.select(train_idx.tolist())
    test_ds = ds.select(test_idx.tolist())

    intents_train = np.array(train_ds["intent"])
    X_train = np.arange(len(train_ds))
    train_idx2, val_idx = _stratified_split(X_train, intents_train, val_size / (1 - test_size), seed)
    final_train = train_ds.select(train_idx2.tolist())
    final_val = train_ds.select(val_idx.tolist())
    return final_train, final_val, test_ds


def intent_label_maps(ds: datasets.Dataset) -> Tuple[dict[str, int], dict[int, str]]:
    intents = sorted(set(ds["intent"]))
    label2id = {label: idx for idx, label in enumerate(intents)}
    id2label = {idx: label for label, idx in label2id.items()}
    return label2id, id2label


def tag_label_maps(ds: datasets.Dataset) -> Tuple[dict[str, int], dict[int, str]]:
    tags = sorted({tag for tags in ds["tags"] for tag in tags})
    label2id = {label: idx for idx, label in enumerate(tags)}
    id2label = {idx: label for label, idx in label2id.items()}
    return label2id, id2label


def summarize(ds: datasets.Dataset) -> dict[str, Any]:
    intent_counts = Counter(ds["intent"])
    tag_counts = Counter(tag for tags in ds["tags"] for tag in tags)
    avg_len = float(np.mean([len(toks) for toks in ds["tokens"]])) if len(ds) else 0.0
    return {
        "num_records": len(ds),
        "intent_counts": intent_counts,
        "tag_counts": tag_counts,
        "avg_tokens": avg_len,
    }
