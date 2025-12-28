"""Train a lightweight router that fuses text/vision/audio embeddings into a triage decision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "models" / "fusion"
DEFAULT_DATASET = Path(__file__).resolve().parents[2] / "data" / "raw" / "fusion" / "fusion_cases.jsonl"
TRIAGE_LABELS = ["EMERGENCY", "URGENT_TODAY", "GP_24_72H", "HOME_CARE"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fusion router training")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ARTIFACTS_DIR / "fusion_router.joblib")
    return parser.parse_args()


def _load_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Fusion dataset {path} missing. Generate embeddings from text/vision/audio adapters first."
        )
    records: list[dict[str, Any]] = []
    with path.open() as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _stack(records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    features = []
    labels = []
    for rec in records:
        text_emb = rec.get("text_embedding", [])
        vision_emb = rec.get("vision_embedding", [])
        audio_emb = rec.get("audio_embedding", [])
        guardrail = rec.get("guardrail_vector", [])
        triage = rec["triage"]
        if triage not in TRIAGE_LABELS:
            continue
        combined = np.concatenate(
            [
                np.array(text_emb, dtype=np.float32),
                np.array(vision_emb, dtype=np.float32),
                np.array(audio_emb, dtype=np.float32),
                np.array(guardrail, dtype=np.float32),
            ]
        )
        features.append(combined)
        labels.append(TRIAGE_LABELS.index(triage))
    return np.stack(features), np.array(labels)


def main() -> None:
    args = parse_args()
    records = _load_records(args.dataset)
    X, y = _stack(records)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )
    clf = LogisticRegression(max_iter=2000, multi_class="multinomial")
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    report = classification_report(
        y_test,
        y_pred,
        target_names=TRIAGE_LABELS,
        digits=3,
    )
    print(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "labels": TRIAGE_LABELS}, args.output)
    print(f"Saved fusion router to {args.output}")


if __name__ == "__main__":
    main()
