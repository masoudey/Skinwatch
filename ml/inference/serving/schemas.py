"""Pydantic request / response schemas for the model server."""

from __future__ import annotations

from pydantic import BaseModel, Field


# ── NLU ─────────────────────────────────────────────────────────────────


class NLURequest(BaseModel):
    text: str = Field(..., min_length=1, description="User utterance")


class IntentResponse(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float] = Field(default_factory=dict)


class EntitySchema(BaseModel):
    label: str
    text: str
    start: int
    end: int
    score: float


class NERResponse(BaseModel):
    entities: list[EntitySchema] = Field(default_factory=list)


class NLUParseResponse(BaseModel):
    """Combined intent + NER – matches the contract expected by
    ``backend/agent/nlu/engine.py`` ``_call_remote``."""

    intent: str
    intent_confidence: float | None = None
    entities: dict[str, list[str]] = Field(default_factory=dict)
    needs_clarification: bool = False


# ── Vision ──────────────────────────────────────────────────────────────


class VisionRequest(BaseModel):
    image_b64: str | None = Field(default=None, description="Base64 encoded image")


class TopKEntry(BaseModel):
    label: str
    score: float


class VisionResponse(BaseModel):
    label: str
    confidence: float
    top_k: list[TopKEntry] = Field(default_factory=list)


# ── Audio ───────────────────────────────────────────────────────────────


class AudioResponse(BaseModel):
    text: str
    language: str = "en"


# ── LLM ─────────────────────────────────────────────────────────────────


class LLMRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    max_tokens: int = Field(default=512, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)


class LLMResponse(BaseModel):
    text: str
    tokens_generated: int = 0
    finish_reason: str = "stop"


# ── Fusion ──────────────────────────────────────────────────────────────


class FusionRequest(BaseModel):
    text_embedding: list[float]
    vision_embedding: list[float]
    audio_embedding: list[float]
    guardrail_vector: list[float]


class FusionResponse(BaseModel):
    triage_level: str
    confidence: float
    probabilities: dict[str, float] = Field(default_factory=dict)


# ── Health ──────────────────────────────────────────────────────────────


class HealthResponse(BaseModel):
    status: str = "ok"
    models_loaded: dict[str, bool] = Field(default_factory=dict)


# ── Metrics ─────────────────────────────────────────────────────────────


class MetricsSnapshot(BaseModel):
    total_requests: int = 0
    total_errors: int = 0
    avg_latency_ms: float = 0.0
    batch_sizes: dict[str, int] = Field(default_factory=dict)
