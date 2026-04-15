"""Intent classification inference pipeline.

Supports both ONNX Runtime (fast CPU/GPU) and native PyTorch execution.
Mirrors the DistilBERT-based classifier trained in
``ml.training.nlu.train_intent``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from ml.inference.pipelines.base import BasePipeline, ONNXMixin

MAX_LENGTH = 96  # matches train_intent.py tokenization


@dataclass
class IntentResult:
    """Structured output from the intent classifier."""

    label: str
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)


class IntentPipeline(ONNXMixin, BasePipeline[str, IntentResult]):
    """Classify user text into a SkinWatch intent.

    Parameters
    ----------
    model_path:
        Path to HuggingFace checkpoint (contains ``config.json``,
        ``tokenizer.json``, and optionally an ONNX export).
    onnx_path:
        Explicit path to an ``.onnx`` file.  If *None* and ``use_onnx``
        is True the pipeline looks for ``model.onnx`` inside *model_path*.
    use_onnx:
        Prefer ONNX Runtime when an exported model is available.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        onnx_path: str | Path | None = None,
        use_onnx: bool = True,
        device: str = "auto",
        dtype: str = "auto",
    ) -> None:
        super().__init__(model_path, device=device, dtype=dtype)
        self._onnx_path = Path(onnx_path) if onnx_path else None
        self._use_onnx = use_onnx
        self._tokenizer: Any = None
        self._model: Any = None
        self._session: Any = None  # onnxruntime.InferenceSession
        self._id2label: dict[int, str] = {}

    # ── loading ─────────────────────────────────────────────────────────

    def load(self) -> None:
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))

        # Resolve ONNX path.
        onnx = self._onnx_path or (self.model_path / "model.onnx")
        if self._use_onnx and onnx.exists():
            self._session = self._load_onnx_session(onnx)
            logger.info("Intent pipeline using ONNX backend")
        else:
            from transformers import AutoModelForSequenceClassification

            self._model = AutoModelForSequenceClassification.from_pretrained(
                str(self.model_path),
                torch_dtype=self.torch_cfg.dtype,
            )
            self._model.to(self.torch_cfg.device)
            self._model.eval()
            logger.info("Intent pipeline using PyTorch backend on {}", self.torch_cfg.device)

        # Read label map from model config.
        self._id2label = self._resolve_id2label()

    def _resolve_id2label(self) -> dict[int, str]:
        """Load ``id2label`` from the HuggingFace config.json."""
        import json

        config_path = self.model_path / "config.json"
        if config_path.exists():
            cfg = json.loads(config_path.read_text())
            raw = cfg.get("id2label", {})
            return {int(k): v for k, v in raw.items()}
        if self._model is not None and hasattr(self._model.config, "id2label"):
            return {int(k): v for k, v in self._model.config.id2label.items()}
        logger.warning("No id2label found – predictions will use integer labels")
        return {}

    # ── inference ───────────────────────────────────────────────────────

    def predict(self, text: str) -> IntentResult:
        self.ensure_loaded()
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: list[str]) -> list[IntentResult]:
        self.ensure_loaded()
        encodings = self._tokenizer(
            texts,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="np" if self._session else "pt",
        )

        if self._session:
            return self._infer_onnx(encodings, len(texts))
        return self._infer_torch(encodings, len(texts))

    # ── backends ────────────────────────────────────────────────────────

    def _infer_onnx(self, encodings: Any, batch_size: int) -> list[IntentResult]:
        feed = {
            "input_ids": encodings["input_ids"].astype(np.int64),
            "attention_mask": encodings["attention_mask"].astype(np.int64),
        }
        (logits,) = self._session.run(None, feed)
        return self._logits_to_results(logits)

    def _infer_torch(self, encodings: Any, batch_size: int) -> list[IntentResult]:
        import torch

        with torch.no_grad():
            inputs = {k: v.to(self.torch_cfg.device) for k, v in encodings.items()}
            outputs = self._model(**inputs)
            logits = outputs.logits.cpu().numpy()
        return self._logits_to_results(logits)

    def _logits_to_results(self, logits: np.ndarray) -> list[IntentResult]:
        """Convert raw logits → softmax → IntentResult list."""
        # Stable softmax.
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs = exp / exp.sum(axis=-1, keepdims=True)

        results: list[IntentResult] = []
        for row in probs:
            idx = int(np.argmax(row))
            label = self._id2label.get(idx, str(idx))
            prob_dict = {
                self._id2label.get(i, str(i)): float(p)
                for i, p in enumerate(row)
            }
            results.append(IntentResult(label=label, confidence=float(row[idx]), probabilities=prob_dict))
        return results
