"""Named Entity Recognition inference pipeline.

Supports ONNX Runtime and native PyTorch.  Mirrors the DistilBERT-based
token tagger trained in ``ml.training.nlu.train_ner``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from ml.inference.pipelines.base import BasePipeline, ONNXMixin

MAX_LENGTH = 96  # matches train_ner.py tokenization


@dataclass
class Entity:
    """A single named entity span."""

    label: str
    text: str
    start: int
    end: int
    score: float


@dataclass
class NERResult:
    """Structured output from the NER tagger."""

    entities: list[Entity] = field(default_factory=list)


class NERPipeline(ONNXMixin, BasePipeline[str, NERResult]):
    """Extract medical entities from user text.

    The pipeline tokenises raw text (not pre-tokenised) and aligns
    sub-word predictions back to character spans using a simple B-/I-
    merging strategy.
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
        self._session: Any = None
        self._id2tag: dict[int, str] = {}

    # ── loading ─────────────────────────────────────────────────────────

    def load(self) -> None:
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))

        onnx = self._onnx_path or (self.model_path / "model.onnx")
        if self._use_onnx and onnx.exists():
            self._session = self._load_onnx_session(onnx)
            logger.info("NER pipeline using ONNX backend")
        else:
            from transformers import AutoModelForTokenClassification

            self._model = AutoModelForTokenClassification.from_pretrained(
                str(self.model_path),
                torch_dtype=self.torch_cfg.dtype,
            )
            self._model.to(self.torch_cfg.device)
            self._model.eval()
            logger.info("NER pipeline using PyTorch backend on {}", self.torch_cfg.device)

        self._id2tag = self._resolve_id2tag()

    def _resolve_id2tag(self) -> dict[int, str]:
        """Load tag vocabulary – first try ``id2tag.txt``, then ``config.json``."""
        tag_file = self.model_path / "id2tag.txt"
        if tag_file.exists():
            tags = tag_file.read_text().strip().splitlines()
            return {i: t for i, t in enumerate(tags)}

        import json

        config_path = self.model_path / "config.json"
        if config_path.exists():
            cfg = json.loads(config_path.read_text())
            raw = cfg.get("id2label", {})
            return {int(k): v for k, v in raw.items()}

        if self._model is not None and hasattr(self._model.config, "id2label"):
            return {int(k): v for k, v in self._model.config.id2label.items()}

        logger.warning("No tag vocabulary found – NER will return integer tags")
        return {}

    # ── inference ───────────────────────────────────────────────────────

    def predict(self, text: str) -> NERResult:
        self.ensure_loaded()
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: list[str]) -> list[NERResult]:
        self.ensure_loaded()
        encodings = self._tokenizer(
            texts,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="np" if self._session else "pt",
            return_offsets_mapping=True,
        )

        # offset_mapping is not an ORT/torch input – pop it before forward.
        offsets = encodings.pop("offset_mapping")
        if hasattr(offsets, "numpy"):
            offsets = offsets.numpy()
        else:
            offsets = np.array(offsets)

        if self._session:
            logits = self._infer_onnx(encodings)
        else:
            logits = self._infer_torch(encodings)

        return self._decode_batch(logits, offsets, texts)

    # ── backends ────────────────────────────────────────────────────────

    def _infer_onnx(self, encodings: Any) -> np.ndarray:
        feed = {
            "input_ids": encodings["input_ids"].astype(np.int64),
            "attention_mask": encodings["attention_mask"].astype(np.int64),
        }
        (logits,) = self._session.run(None, feed)
        return logits

    def _infer_torch(self, encodings: Any) -> np.ndarray:
        import torch

        with torch.no_grad():
            inputs = {k: v.to(self.torch_cfg.device) for k, v in encodings.items()}
            outputs = self._model(**inputs)
            return outputs.logits.cpu().numpy()

    # ── decoding / span merging ─────────────────────────────────────────

    def _decode_batch(
        self,
        logits: np.ndarray,
        offsets: np.ndarray,
        texts: list[str],
    ) -> list[NERResult]:
        # softmax
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs = exp / exp.sum(axis=-1, keepdims=True)
        preds = np.argmax(probs, axis=-1)

        results: list[NERResult] = []
        for b in range(len(texts)):
            entities = self._merge_spans(preds[b], probs[b], offsets[b], texts[b])
            results.append(NERResult(entities=entities))
        return results

    def _merge_spans(
        self,
        token_preds: np.ndarray,
        token_probs: np.ndarray,
        token_offsets: np.ndarray,
        text: str,
    ) -> list[Entity]:
        """Merge B-/I- sub-word predictions into contiguous entity spans."""
        entities: list[Entity] = []
        current_label: str | None = None
        current_start: int = 0
        current_end: int = 0
        current_scores: list[float] = []

        for idx, (pred_id, offset) in enumerate(zip(token_preds, token_offsets)):
            start, end = int(offset[0]), int(offset[1])
            if start == 0 and end == 0:
                # Special token ([CLS], [SEP], [PAD]).
                if current_label:
                    entities.append(self._build_entity(
                        current_label, current_start, current_end, current_scores, text,
                    ))
                    current_label = None
                continue

            tag = self._id2tag.get(int(pred_id), "O")
            if tag == "O":
                if current_label:
                    entities.append(self._build_entity(
                        current_label, current_start, current_end, current_scores, text,
                    ))
                    current_label = None
                continue

            prefix, label = (tag.split("-", 1) + [""])[:2] if "-" in tag else ("B", tag)

            if prefix == "B" or label != current_label:
                # Start new entity.
                if current_label:
                    entities.append(self._build_entity(
                        current_label, current_start, current_end, current_scores, text,
                    ))
                current_label = label
                current_start = start
                current_end = end
                current_scores = [float(token_probs[idx][pred_id])]
            else:
                # Continue current entity (I- tag).
                current_end = end
                current_scores.append(float(token_probs[idx][pred_id]))

        if current_label:
            entities.append(self._build_entity(
                current_label, current_start, current_end, current_scores, text,
            ))
        return entities

    @staticmethod
    def _build_entity(
        label: str,
        start: int,
        end: int,
        scores: list[float],
        text: str,
    ) -> Entity:
        return Entity(
            label=label,
            text=text[start:end],
            start=start,
            end=end,
            score=float(np.mean(scores)) if scores else 0.0,
        )
