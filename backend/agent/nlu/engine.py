from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from loguru import logger
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    pipeline,
)

from backend.agent.nlu import vocab
from backend.agent.memory import short_term as dialog  # for logging memory of intents/entities


@dataclass
class NLUResult:
    intent: str
    entities: dict[str, Any]
    intent_confidence: float | None = None
    raw_intent: str | None = None
    needs_clarification: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "entities": self.entities,
            "intent_confidence": self.intent_confidence,
            "raw_intent": self.raw_intent,
            "needs_clarification": self.needs_clarification,
        }


class NLUEngine:
    def __init__(
        self,
        model_path: str | None = None,
        remote_url: str | None = None,
        intent_model_path: str | None = None,
        ner_model_path: str | None = None,
        intent_confidence_threshold: float | None = None,
    ) -> None:
        self.model_path = model_path
        self.remote_url = remote_url
        self.intent_model_path = intent_model_path
        self.ner_model_path = ner_model_path
        self.intent_confidence_threshold = intent_confidence_threshold
        self._tokenizer = None
        self._model = None
        self._pipeline = None
        self._intent_tokenizer = None
        self._intent_model = None
        self._intent_pipeline = None
        self._ner_tokenizer = None
        self._ner_model = None
        self._ner_pipeline = None

    # Public API
    def parse(self, text: str) -> NLUResult:
        if not text.strip():
            return NLUResult(intent="triage", entities={})
        text = text.strip()

        if self.remote_url:
            try:
                return self._call_remote(text)
            except Exception as exc:  # pragma: no cover - remote
                logger.warning("Remote NLU failed, falling back to local heuristics: {}", exc)

        if self.intent_model_path or self.ner_model_path or self.model_path:
            try:
                return self._infer_local_model(text)
            except Exception as exc:  # pragma: no cover - model load
                logger.warning("Local NLU model failed, falling back to heuristics: {}", exc)

        return self._heuristic_parse(text)

    def _call_remote(self, text: str) -> NLUResult:
        with httpx.Client(timeout=10) as client:
            resp = client.post(self.remote_url, json={"text": text})
            resp.raise_for_status()
            data = resp.json()
        intent = data.get("intent") or "triage"
        entities = data.get("entities") or {}
        intent_confidence = data.get("intent_confidence")
        if intent_confidence is None:
            intent_confidence = data.get("confidence")
        raw_intent = data.get("raw_intent")
        needs_clarification = bool(data.get("needs_clarification"))
        if (
            intent_confidence is not None
            and self.intent_confidence_threshold is not None
            and float(intent_confidence) < self.intent_confidence_threshold
        ):
            needs_clarification = True
        if needs_clarification:
            raw_intent = raw_intent or intent
            intent = "needs_clarification"
        return NLUResult(
            intent=intent,
            entities=entities,
            intent_confidence=float(intent_confidence) if intent_confidence is not None else None,
            raw_intent=raw_intent,
            needs_clarification=needs_clarification,
        )

    def _infer_local_model(self, text: str) -> NLUResult:
        has_intent = self._path_exists(self.intent_model_path)
        has_ner = self._path_exists(self.ner_model_path)

        if has_intent or has_ner:
            if has_intent and not self._intent_pipeline:
                self._load_intent_pipeline()
            if has_ner and not self._ner_pipeline:
                self._load_ner_pipeline()

            raw_intent = None
            intent_confidence = None
            intent = None
            entities: dict[str, Any] = {}
            needs_clarification = False
            if self._intent_pipeline:
                raw_intent, intent_confidence = self._infer_intent(text)
                intent = raw_intent
            if self._ner_pipeline:
                entities = self._infer_entities(text)
            if (
                intent_confidence is not None
                and self.intent_confidence_threshold is not None
                and intent_confidence < self.intent_confidence_threshold
            ):
                needs_clarification = True
                if intent:
                    intent = "needs_clarification"
            if not intent:
                intent = self._heuristic_intent(text)
                raw_intent = raw_intent or intent
            entities = self._merge_with_vocab(text, entities)
            return NLUResult(
                intent=intent or "triage",
                entities=entities,
                intent_confidence=intent_confidence,
                raw_intent=raw_intent,
                needs_clarification=needs_clarification,
            )

        return self._infer_legacy_model(text)

    def _infer_legacy_model(self, text: str) -> NLUResult:
        if not self._pipeline:
            self._load_pipeline()
        outputs = self._pipeline(text)
        entities: dict[str, Any] = {}
        intent = None
        for item in outputs:
            label = item.get("entity_group") or item.get("entity")
            word = item.get("word")
            if not label:
                continue
            if label.lower().startswith("intent"):
                intent = label.split("-", maxsplit=1)[-1] if "-" in label else (word or "").lower()
                continue
            normalized_label = label.replace("B-", "").replace("I-", "").lower()
            entities.setdefault(normalized_label, [])
            if word and word not in entities[normalized_label]:
                entities[normalized_label].append(word)
        if not intent:
            intent = self._heuristic_intent(text)
        entities = self._merge_with_vocab(text, entities)
        return NLUResult(intent=intent or "triage", entities=entities, raw_intent=intent)

    def _infer_intent(self, text: str) -> tuple[str | None, float | None]:
        outputs = self._intent_pipeline(text)
        label = None
        score = None
        if isinstance(outputs, list):
            if outputs and isinstance(outputs[0], dict):
                label = outputs[0].get("label")
                score = outputs[0].get("score")
            elif outputs and isinstance(outputs[0], list):
                best = max(outputs[0], key=lambda x: x.get("score", 0.0))
                label = best.get("label")
                score = best.get("score")
        elif isinstance(outputs, dict):
            label = outputs.get("label")
            score = outputs.get("score")

        if label and label.upper().startswith("LABEL_") and self._intent_model is not None:
            try:
                idx = int(label.split("_", 1)[1])
                label = self._intent_model.config.id2label.get(idx, label)
            except Exception:
                pass

        if label and label.lower().startswith("intent"):
            label = label.split("-", maxsplit=1)[-1]

        label = (label or "").lower().strip()
        allowed = set(vocab.INTENTS) | {"other"}
        if label in allowed:
            return label, float(score) if score is not None else None
        return None, float(score) if score is not None else None

    def _infer_entities(self, text: str) -> dict[str, Any]:
        outputs = self._ner_pipeline(text)
        return self._extract_entities(outputs)

    def _extract_entities(self, outputs: list[dict[str, Any]]) -> dict[str, Any]:
        entities: dict[str, Any] = {}
        for item in outputs:
            label = item.get("entity_group") or item.get("entity")
            word = item.get("word")
            if not label:
                continue
            normalized_label = label.replace("B-", "").replace("I-", "").lower()
            entities.setdefault(normalized_label, [])
            if word and word not in entities[normalized_label]:
                entities[normalized_label].append(word)
        return entities

    def _load_pipeline(self) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self._model = AutoModelForTokenClassification.from_pretrained(self.model_path)
        self._pipeline = pipeline(
            "token-classification",
            model=self._model,
            tokenizer=self._tokenizer,
            aggregation_strategy="simple",
        )

    def _load_intent_pipeline(self) -> None:
        self._intent_tokenizer = AutoTokenizer.from_pretrained(self.intent_model_path)
        self._intent_model = AutoModelForSequenceClassification.from_pretrained(self.intent_model_path)
        self._intent_pipeline = pipeline(
            "text-classification",
            model=self._intent_model,
            tokenizer=self._intent_tokenizer,
        )

    def _load_ner_pipeline(self) -> None:
        self._ner_tokenizer = AutoTokenizer.from_pretrained(self.ner_model_path)
        self._ner_model = AutoModelForTokenClassification.from_pretrained(self.ner_model_path)
        self._ner_pipeline = pipeline(
            "token-classification",
            model=self._ner_model,
            tokenizer=self._ner_tokenizer,
            aggregation_strategy="simple",
        )

    def _heuristic_intent(self, text: str) -> str:
        lower = text.lower()
        for intent, keywords in vocab.INTENTS.items():
            if any(k in lower for k in keywords):
                return intent
        return "triage"

    def _merge_with_vocab(self, text: str, entities: dict[str, Any]) -> dict[str, Any]:
        lower = text.lower()
        for ent_name, vocab_set in vocab.CONTROLLED_VOCABS.items():
            matches = {term for term in vocab_set if term in lower}
            if matches:
                existing = set(entities.get(ent_name, []))
                entities[ent_name] = sorted(existing | matches)

        for ent_name, pattern in vocab.ENTITY_PATTERNS.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                if ent_name == "blood_pressure":
                    entities["vital_type"] = sorted(set(entities.get("vital_type", [])) | {"blood pressure"})
                    entities["value"] = match.group(0)
                else:
                    entities[ent_name] = match.group(0)
        return entities

    def _heuristic_parse(self, text: str) -> NLUResult:
        intent = self._heuristic_intent(text)
        entities: dict[str, Any] = {}
        entities = self._merge_with_vocab(text, entities)
        return NLUResult(intent=intent, entities=entities, raw_intent=intent)

    def _path_exists(self, path: str | None) -> bool:
        return bool(path) and Path(path).exists()

    # Memory hooks (optional)
    def log(self, patient_id: str | None, raw_text: str, result: NLUResult, source: str = "chat") -> None:
        dialog.log_nlu_event(patient_id, raw_text, result.to_dict(), source)
