"""Evaluate ASR models on medical speech datasets.

Computes Word Error Rate (WER), Character Error Rate (CER), and
domain-specific medical term accuracy.

Usage::

    python -m ml.evaluation.audio_eval \\
        --model-path ml/models/audio/paralinguistics \\
        --dataset common_voice_en \\
        --output ml/evaluation/reports/audio_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from ml.training.hardware import configure_torch

ARTIFACTS_DIR = Path(__file__).resolve().parent / "reports"

MEDICAL_TERMS = [
    "rash", "lesion", "melanoma", "eczema", "psoriasis", "dermatitis",
    "mole", "biopsy", "itching", "swelling", "blister", "ulcer",
    "hydrocortisone", "prednisone", "antihistamine", "corticosteroid",
    "inflammation", "infection", "fungal", "bacterial", "allergic",
    "bleeding", "discharge", "numbness", "tingling", "burning",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SkinWatch ASR model")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--base-model", type=str, default="openai/whisper-base")
    parser.add_argument("--dataset", choices=["common_voice_en", "medical_speech_urat", "hope_tts_triage"],
                        default="common_voice_en")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--output", type=Path, default=ARTIFACTS_DIR / "audio_report.json")
    return parser.parse_args()


def _edit_distance(ref: list[str], hyp: list[str]) -> int:
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[n][m]


def compute_wer(references: list[str], hypotheses: list[str]) -> float:
    total_edits = total_words = 0
    for ref, hyp in zip(references, hypotheses):
        ref_words, hyp_words = ref.lower().split(), hyp.lower().split()
        total_edits += _edit_distance(ref_words, hyp_words)
        total_words += len(ref_words)
    return total_edits / max(total_words, 1)


def compute_cer(references: list[str], hypotheses: list[str]) -> float:
    total_edits = total_chars = 0
    for ref, hyp in zip(references, hypotheses):
        total_edits += _edit_distance(list(ref.lower()), list(hyp.lower()))
        total_chars += len(ref)
    return total_edits / max(total_chars, 1)


def compute_medical_term_accuracy(references: list[str], hypotheses: list[str]) -> dict[str, Any]:
    term_hits: dict[str, dict[str, int]] = {t: {"found": 0, "total": 0} for t in MEDICAL_TERMS}

    for ref, hyp in zip(references, hypotheses):
        ref_lower, hyp_lower = ref.lower(), hyp.lower()
        for term in MEDICAL_TERMS:
            if term in ref_lower:
                term_hits[term]["total"] += 1
                if term in hyp_lower:
                    term_hits[term]["found"] += 1

    total = sum(v["total"] for v in term_hits.values())
    found = sum(v["found"] for v in term_hits.values())
    per_term = {t: round(v["found"] / v["total"], 4) for t, v in term_hits.items() if v["total"] > 0}

    return {
        "medical_term_recall": round(found / max(total, 1), 4),
        "terms_evaluated": total,
        "per_term": per_term,
    }


def main() -> None:
    args = parse_args()
    configure_torch(args.device, args.dtype)

    from ml.inference.pipelines.audio_pipeline import AudioPipeline
    pipeline = AudioPipeline(args.model_path, base_model=args.base_model, device=args.device, dtype=args.dtype)
    pipeline.ensure_loaded()

    from datasets import Audio, load_dataset
    from ml.training.audio.train_paralinguistics import DATASETS
    spec = DATASETS[args.dataset]
    ds = load_dataset(spec.hf_id, spec.config, split=args.split)
    ds = ds.cast_column(spec.audio_column, Audio(sampling_rate=16000))
    if args.max_samples:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    references, hypotheses = [], []
    for i, example in enumerate(ds):
        ref = example[spec.text_column]
        audio = example[spec.audio_column]
        waveform = np.array(audio["array"], dtype=np.float32)
        result = pipeline.predict(waveform, sampling_rate=audio["sampling_rate"])
        references.append(ref)
        hypotheses.append(result.text)
        if (i + 1) % 50 == 0:
            logger.info("Processed {}/{}", i + 1, len(ds))

    wer = compute_wer(references, hypotheses)
    cer = compute_cer(references, hypotheses)
    med = compute_medical_term_accuracy(references, hypotheses)

    report = {
        "dataset": args.dataset, "split": args.split, "n_samples": len(references),
        "wer": round(wer, 4), "cer": round(cer, 4), "medical_term_accuracy": med,
    }

    print(f"\nASR eval – {args.dataset}, n={len(references)}")
    print(f"WER: {wer:.4f}  CER: {cer:.4f}  Med-term recall: {med['medical_term_recall']:.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
