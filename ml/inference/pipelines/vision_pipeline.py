"""Vision classification inference pipeline for skin-lesion images.

Supports ONNX Runtime and native PyTorch.  Works with any HuggingFace
``AutoModelForImageClassification`` checkpoint (ResNet, ConvNeXt, ViT)
as trained in ``ml.training.vision.train_classifier``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from ml.inference.pipelines.base import BasePipeline, ONNXMixin


@dataclass
class VisionResult:
    """Structured output from the vision classifier."""

    label: str
    confidence: float
    top_k: list[tuple[str, float]] = field(default_factory=list)


class VisionPipeline(ONNXMixin, BasePipeline[Any, VisionResult]):
    """Classify a dermatology image into a diagnostic category.

    Accepts PIL images, raw bytes, numpy arrays, or file paths.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        onnx_path: str | Path | None = None,
        use_onnx: bool = True,
        device: str = "auto",
        dtype: str = "auto",
        top_k: int = 5,
    ) -> None:
        super().__init__(model_path, device=device, dtype=dtype)
        self._onnx_path = Path(onnx_path) if onnx_path else None
        self._use_onnx = use_onnx
        self._top_k = top_k
        self._processor: Any = None
        self._model: Any = None
        self._session: Any = None
        self._id2label: dict[int, str] = {}

    # ── loading ─────────────────────────────────────────────────────────

    def load(self) -> None:
        from transformers import AutoImageProcessor

        self._processor = AutoImageProcessor.from_pretrained(str(self.model_path))

        onnx = self._onnx_path or (self.model_path / "model.onnx")
        if self._use_onnx and onnx.exists():
            self._session = self._load_onnx_session(onnx)
            logger.info("Vision pipeline using ONNX backend")
        else:
            from transformers import AutoModelForImageClassification

            self._model = AutoModelForImageClassification.from_pretrained(
                str(self.model_path),
                torch_dtype=self.torch_cfg.dtype,
            )
            self._model.to(self.torch_cfg.device)
            self._model.eval()
            logger.info("Vision pipeline using PyTorch backend on {}", self.torch_cfg.device)

        self._id2label = self._resolve_id2label()

    def _resolve_id2label(self) -> dict[int, str]:
        import json

        config_path = self.model_path / "config.json"
        if config_path.exists():
            cfg = json.loads(config_path.read_text())
            raw = cfg.get("id2label", {})
            return {int(k): v for k, v in raw.items()}
        if self._model is not None and hasattr(self._model.config, "id2label"):
            return {int(k): v for k, v in self._model.config.id2label.items()}
        return {}

    # ── image normalisation ─────────────────────────────────────────────

    @staticmethod
    def _to_pil(image: Any):
        """Coerce various image representations to a PIL Image."""
        from PIL import Image as PILImage

        if isinstance(image, PILImage.Image):
            return image.convert("RGB")
        if isinstance(image, (bytes, bytearray)):
            return PILImage.open(BytesIO(image)).convert("RGB")
        if isinstance(image, (str, Path)):
            return PILImage.open(image).convert("RGB")
        if isinstance(image, np.ndarray):
            return PILImage.fromarray(image).convert("RGB")
        raise TypeError(f"Unsupported image type: {type(image)}")

    # ── inference ───────────────────────────────────────────────────────

    def predict(self, image: Any) -> VisionResult:
        self.ensure_loaded()
        return self.predict_batch([image])[0]

    def predict_batch(self, images: list[Any]) -> list[VisionResult]:
        self.ensure_loaded()
        pil_images = [self._to_pil(img) for img in images]
        processed = self._processor(
            images=pil_images,
            return_tensors="np" if self._session else "pt",
        )

        if self._session:
            logits = self._infer_onnx(processed)
        else:
            logits = self._infer_torch(processed)

        return self._logits_to_results(logits)

    # ── backends ────────────────────────────────────────────────────────

    def _infer_onnx(self, processed: Any) -> np.ndarray:
        feed = {"pixel_values": processed["pixel_values"].astype(np.float32)}
        (logits,) = self._session.run(None, feed)
        return logits

    def _infer_torch(self, processed: Any) -> np.ndarray:
        import torch

        with torch.no_grad():
            inputs = {k: v.to(self.torch_cfg.device) for k, v in processed.items()}
            outputs = self._model(**inputs)
            return outputs.logits.cpu().numpy()

    def _logits_to_results(self, logits: np.ndarray) -> list[VisionResult]:
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs = exp / exp.sum(axis=-1, keepdims=True)

        results: list[VisionResult] = []
        for row in probs:
            sorted_indices = np.argsort(row)[::-1]
            top_idx = sorted_indices[0]
            label = self._id2label.get(int(top_idx), str(top_idx))

            top_k = [
                (self._id2label.get(int(i), str(i)), float(row[i]))
                for i in sorted_indices[: self._top_k]
            ]
            results.append(VisionResult(
                label=label,
                confidence=float(row[top_idx]),
                top_k=top_k,
            ))
        return results
