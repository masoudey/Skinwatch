"""Multimodal fusion router inference pipeline.

Loads a trained scikit-learn LogisticRegression model (saved via joblib)
from ``ml.training.fusion.train_fusion_router`` and predicts triage
levels from concatenated text/vision/audio embeddings + guardrail vectors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from ml.inference.pipelines.base import BasePipeline

TRIAGE_LABELS = ["EMERGENCY", "URGENT_TODAY", "GP_24_72H", "HOME_CARE"]


@dataclass
class FusionResult:
    """Structured output from the fusion router."""

    triage_level: str
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)


class FusionPipeline(BasePipeline[dict[str, np.ndarray], FusionResult]):
    """Lightweight multimodal fusion router.

    Takes pre-computed embeddings from text, vision, and audio pipelines
    plus a binary guardrail vector and outputs a triage-level prediction.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cpu",
        dtype: str = "fp32",
    ) -> None:
        super().__init__(model_path, device=device, dtype=dtype)
        self._model: Any = None
        self._labels: list[str] = TRIAGE_LABELS

    def load(self) -> None:
        import joblib

        artifact = joblib.load(str(self.model_path))
        self._model = artifact["model"]
        self._labels = artifact.get("labels", TRIAGE_LABELS)
        logger.info("Fusion router loaded from {}", self.model_path)

    def predict(self, inputs: dict[str, np.ndarray]) -> FusionResult:
        """Predict triage level from embedding dict.

        Parameters
        ----------
        inputs:
            Dictionary with keys ``text_embedding``, ``vision_embedding``,
            ``audio_embedding``, ``guardrail_vector`` – each a 1-D numpy
            array.  Missing keys are replaced with zero-length arrays.
        """
        self.ensure_loaded()
        return self.predict_batch([inputs])[0]

    def predict_batch(self, inputs: list[dict[str, np.ndarray]]) -> list[FusionResult]:
        self.ensure_loaded()
        features = self._stack(inputs)
        probs = self._model.predict_proba(features)
        preds = np.argmax(probs, axis=-1)

        results: list[FusionResult] = []
        for i, pred_idx in enumerate(preds):
            prob_dict = {
                self._labels[j]: float(probs[i][j])
                for j in range(len(self._labels))
            }
            results.append(FusionResult(
                triage_level=self._labels[pred_idx],
                confidence=float(probs[i][pred_idx]),
                probabilities=prob_dict,
            ))
        return results

    @staticmethod
    def _stack(inputs: list[dict[str, np.ndarray]]) -> np.ndarray:
        rows: list[np.ndarray] = []
        for inp in inputs:
            combined = np.concatenate([
                np.asarray(inp.get("text_embedding", []), dtype=np.float32),
                np.asarray(inp.get("vision_embedding", []), dtype=np.float32),
                np.asarray(inp.get("audio_embedding", []), dtype=np.float32),
                np.asarray(inp.get("guardrail_vector", []), dtype=np.float32),
            ])
            rows.append(combined)
        return np.stack(rows)
