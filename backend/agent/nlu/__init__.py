from __future__ import annotations

from functools import lru_cache

from backend.api.app.settings import get_settings
from backend.agent.nlu.engine import NLUEngine


@lru_cache(maxsize=1)
def get_nlu_engine() -> NLUEngine:
    settings = get_settings()
    return NLUEngine(
        model_path=settings.nlu_model_path,
        remote_url=settings.nlu_remote_url,
        intent_model_path=settings.nlu_intent_model_path,
        ner_model_path=settings.nlu_ner_model_path,
        intent_confidence_threshold=settings.nlu_intent_confidence_threshold,
    )


__all__ = ["get_nlu_engine", "NLUEngine"]
