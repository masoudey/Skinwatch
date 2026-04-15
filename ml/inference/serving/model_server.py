"""FastAPI model server with dynamic request batching.

Exposes all SkinWatch inference pipelines behind a unified HTTP API that
the backend agent can call.  Supports:

* Intent classification  (``POST /v1/nlu/intent``)
* Named-entity recognition  (``POST /v1/nlu/ner``)
* Combined NLU parse  (``POST /v1/nlu/parse``)
* Vision classification  (``POST /v1/vision/classify``)
* Audio transcription  (``POST /v1/audio/transcribe``)
* LLM text generation  (``POST /v1/llm/generate``)
* Fusion triage router  (``POST /v1/fusion/triage``)
* Health / readiness probes  (``GET /health``, ``GET /healthz``, ``GET /readyz``)
* Prometheus-style metrics  (``GET /metrics``)

Run with::

    uvicorn ml.inference.serving.model_server:app --host 0.0.0.0 --port 7000
"""

from __future__ import annotations

import base64
import time
from collections import deque
from contextlib import asynccontextmanager
from threading import Lock
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from ml.inference.serving.batching import DynamicBatcher
from ml.inference.serving.schemas import (
    AudioResponse,
    EntitySchema,
    FusionRequest,
    FusionResponse,
    HealthResponse,
    IntentResponse,
    LLMRequest,
    LLMResponse,
    NERResponse,
    NLUParseResponse,
    NLURequest,
    TopKEntry,
    VisionRequest,
    VisionResponse,
)
from ml.inference.settings import InferenceSettings, get_inference_settings


# ═══════════════════════════════════════════════════════════════════════
#  Metrics (lightweight in-process store)
# ═══════════════════════════════════════════════════════════════════════


class _Metrics:
    def __init__(self) -> None:
        self._lock = Lock()
        self.request_count: int = 0
        self.error_count: int = 0
        self.latencies: deque[float] = deque(maxlen=1000)

    def record(self, latency_ms: float, error: bool = False) -> None:
        with self._lock:
            self.request_count += 1
            self.latencies.append(latency_ms)
            if error:
                self.error_count += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg = sum(self.latencies) / len(self.latencies) if self.latencies else 0.0
            return {
                "total_requests": self.request_count,
                "total_errors": self.error_count,
                "avg_latency_ms": round(avg, 2),
            }


metrics = _Metrics()


# ═══════════════════════════════════════════════════════════════════════
#  Pipeline state (populated during lifespan)
# ═══════════════════════════════════════════════════════════════════════


class _PipelineState:
    """Holds loaded pipelines and their batchers."""

    def __init__(self) -> None:
        self.intent: Any = None
        self.ner: Any = None
        self.vision: Any = None
        self.audio: Any = None
        self.llm: Any = None
        self.fusion: Any = None

        self.intent_batcher: DynamicBatcher | None = None
        self.ner_batcher: DynamicBatcher | None = None
        self.vision_batcher: DynamicBatcher | None = None

    def loaded(self) -> dict[str, bool]:
        return {
            "intent": self.intent is not None and self.intent.is_loaded,
            "ner": self.ner is not None and self.ner.is_loaded,
            "vision": self.vision is not None and self.vision.is_loaded,
            "audio": self.audio is not None and self.audio.is_loaded,
            "llm": self.llm is not None and self.llm.is_loaded,
            "fusion": self.fusion is not None and self.fusion.is_loaded,
        }


state = _PipelineState()


# ═══════════════════════════════════════════════════════════════════════
#  Lifespan – load models on startup
# ═══════════════════════════════════════════════════════════════════════


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_inference_settings()
    logger.info("Model server starting – loading pipelines...")

    # ── Intent ──────────────────────────────────────────────────────
    if settings.intent_model_path:
        from ml.inference.pipelines.intent_pipeline import IntentPipeline

        state.intent = IntentPipeline(
            settings.intent_model_path,
            onnx_path=settings.onnx_intent_path,
            use_onnx=settings.use_onnx,
            device=settings.device,
            dtype=settings.dtype,
        )
        state.intent.ensure_loaded()
        state.intent_batcher = DynamicBatcher(
            state.intent.predict_batch,
            max_batch_size=settings.batch_max_size,
            max_wait_ms=settings.batch_timeout_ms,
            name="intent",
        )
        await state.intent_batcher.start()

    # ── NER ─────────────────────────────────────────────────────────
    if settings.ner_model_path:
        from ml.inference.pipelines.ner_pipeline import NERPipeline

        state.ner = NERPipeline(
            settings.ner_model_path,
            onnx_path=settings.onnx_ner_path,
            use_onnx=settings.use_onnx,
            device=settings.device,
            dtype=settings.dtype,
        )
        state.ner.ensure_loaded()
        state.ner_batcher = DynamicBatcher(
            state.ner.predict_batch,
            max_batch_size=settings.batch_max_size,
            max_wait_ms=settings.batch_timeout_ms,
            name="ner",
        )
        await state.ner_batcher.start()

    # ── Vision ──────────────────────────────────────────────────────
    if settings.vision_model_path:
        from ml.inference.pipelines.vision_pipeline import VisionPipeline

        state.vision = VisionPipeline(
            settings.vision_model_path,
            onnx_path=settings.onnx_vision_path,
            use_onnx=settings.use_onnx,
            device=settings.device,
            dtype=settings.dtype,
        )
        state.vision.ensure_loaded()
        state.vision_batcher = DynamicBatcher(
            state.vision.predict_batch,
            max_batch_size=settings.batch_max_size,
            max_wait_ms=settings.batch_timeout_ms,
            name="vision",
        )
        await state.vision_batcher.start()

    # ── Audio ───────────────────────────────────────────────────────
    if settings.audio_model_path:
        from ml.inference.pipelines.audio_pipeline import AudioPipeline

        state.audio = AudioPipeline(
            settings.audio_model_path,
            device=settings.device,
            dtype=settings.dtype,
        )
        state.audio.ensure_loaded()

    # ── LLM ─────────────────────────────────────────────────────────
    if settings.vllm_base_url and settings.vllm_model_id:
        from ml.inference.pipelines.llm_pipeline import VLLMPipeline

        state.llm = VLLMPipeline(
            settings.vllm_base_url,
            settings.vllm_model_id,
        )
        state.llm.ensure_loaded()
    elif settings.llm_model_path:
        from ml.inference.pipelines.llm_pipeline import LocalLLMPipeline

        state.llm = LocalLLMPipeline(
            settings.llm_model_path,
            quantization=settings.llm_quantization,
            device=settings.device,
            dtype=settings.dtype,
        )
        state.llm.ensure_loaded()

    # ── Fusion ──────────────────────────────────────────────────────
    if settings.fusion_model_path:
        from ml.inference.pipelines.fusion_pipeline import FusionPipeline

        state.fusion = FusionPipeline(settings.fusion_model_path)
        state.fusion.ensure_loaded()

    logger.info("Pipelines loaded: {}", state.loaded())
    yield

    # ── Shutdown ────────────────────────────────────────────────────
    for batcher in (state.intent_batcher, state.ner_batcher, state.vision_batcher):
        if batcher:
            await batcher.stop()
    logger.info("Model server shutdown complete")


# ═══════════════════════════════════════════════════════════════════════
#  App
# ═══════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="SkinWatch Model Server",
    version="0.1.0",
    description="Unified inference API for NLU, vision, audio, LLM, and fusion models.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── helpers ─────────────────────────────────────────────────────────────


def _require(pipeline: Any, name: str) -> None:
    if pipeline is None:
        raise HTTPException(status_code=503, detail=f"{name} pipeline not loaded")


# ═══════════════════════════════════════════════════════════════════════
#  Routes – NLU
# ═══════════════════════════════════════════════════════════════════════


@app.post("/v1/nlu/intent", response_model=IntentResponse)
async def nlu_intent(req: NLURequest) -> IntentResponse:
    _require(state.intent, "intent")
    t0 = time.monotonic()
    try:
        if state.intent_batcher:
            result = await state.intent_batcher.submit(req.text)
        else:
            result = state.intent.predict(req.text)
        metrics.record((time.monotonic() - t0) * 1000)
        return IntentResponse(
            label=result.label,
            confidence=result.confidence,
            probabilities=result.probabilities,
        )
    except Exception as exc:
        metrics.record((time.monotonic() - t0) * 1000, error=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/v1/nlu/ner", response_model=NERResponse)
async def nlu_ner(req: NLURequest) -> NERResponse:
    _require(state.ner, "ner")
    t0 = time.monotonic()
    try:
        if state.ner_batcher:
            result = await state.ner_batcher.submit(req.text)
        else:
            result = state.ner.predict(req.text)
        metrics.record((time.monotonic() - t0) * 1000)
        return NERResponse(
            entities=[
                EntitySchema(
                    label=e.label, text=e.text,
                    start=e.start, end=e.end, score=e.score,
                )
                for e in result.entities
            ],
        )
    except Exception as exc:
        metrics.record((time.monotonic() - t0) * 1000, error=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/v1/nlu/parse", response_model=NLUParseResponse)
async def nlu_parse(req: NLURequest) -> NLUParseResponse:
    """Combined intent + NER endpoint.

    Returns the format expected by ``backend/agent/nlu/engine.py``
    ``_call_remote``.
    """
    _require(state.intent, "intent")
    _require(state.ner, "ner")
    t0 = time.monotonic()
    try:
        if state.intent_batcher:
            intent_result = await state.intent_batcher.submit(req.text)
        else:
            intent_result = state.intent.predict(req.text)

        if state.ner_batcher:
            ner_result = await state.ner_batcher.submit(req.text)
        else:
            ner_result = state.ner.predict(req.text)

        # Group entities by label.
        entities: dict[str, list[str]] = {}
        for ent in ner_result.entities:
            entities.setdefault(ent.label, []).append(ent.text)

        metrics.record((time.monotonic() - t0) * 1000)
        return NLUParseResponse(
            intent=intent_result.label,
            intent_confidence=intent_result.confidence,
            entities=entities,
            needs_clarification=intent_result.confidence < 0.55,
        )
    except Exception as exc:
        metrics.record((time.monotonic() - t0) * 1000, error=True)
        raise HTTPException(status_code=500, detail=str(exc))


# ═══════════════════════════════════════════════════════════════════════
#  Routes – Vision
# ═══════════════════════════════════════════════════════════════════════


@app.post("/v1/vision/classify", response_model=VisionResponse)
async def vision_classify(
    req: VisionRequest | None = None,
    file: UploadFile | None = File(default=None),
) -> VisionResponse:
    _require(state.vision, "vision")
    t0 = time.monotonic()
    try:
        if file is not None:
            image_bytes = await file.read()
        elif req and req.image_b64:
            image_bytes = base64.b64decode(req.image_b64)
        else:
            raise HTTPException(status_code=400, detail="Provide image_b64 or upload a file")

        if state.vision_batcher:
            result = await state.vision_batcher.submit(image_bytes)
        else:
            result = state.vision.predict(image_bytes)

        metrics.record((time.monotonic() - t0) * 1000)
        return VisionResponse(
            label=result.label,
            confidence=result.confidence,
            top_k=[TopKEntry(label=l, score=s) for l, s in result.top_k],
        )
    except HTTPException:
        raise
    except Exception as exc:
        metrics.record((time.monotonic() - t0) * 1000, error=True)
        raise HTTPException(status_code=500, detail=str(exc))


# ═══════════════════════════════════════════════════════════════════════
#  Routes – Audio
# ═══════════════════════════════════════════════════════════════════════


@app.post("/v1/audio/transcribe", response_model=AudioResponse)
async def audio_transcribe(file: UploadFile = File(...)) -> AudioResponse:
    _require(state.audio, "audio")
    t0 = time.monotonic()
    try:
        audio_bytes = await file.read()

        import soundfile as sf
        import io

        waveform, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)  # stereo → mono

        result = state.audio.predict(waveform, sampling_rate=sr)
        metrics.record((time.monotonic() - t0) * 1000)
        return AudioResponse(text=result.text, language=result.language)
    except Exception as exc:
        metrics.record((time.monotonic() - t0) * 1000, error=True)
        raise HTTPException(status_code=500, detail=str(exc))


# ═══════════════════════════════════════════════════════════════════════
#  Routes – LLM
# ═══════════════════════════════════════════════════════════════════════


@app.post("/v1/llm/generate", response_model=LLMResponse)
async def llm_generate(req: LLMRequest) -> LLMResponse:
    _require(state.llm, "llm")
    t0 = time.monotonic()
    try:
        result = state.llm.predict(
            req.prompt,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
        )
        metrics.record((time.monotonic() - t0) * 1000)
        return LLMResponse(
            text=result.text,
            tokens_generated=result.tokens_generated,
            finish_reason=result.finish_reason,
        )
    except Exception as exc:
        metrics.record((time.monotonic() - t0) * 1000, error=True)
        raise HTTPException(status_code=500, detail=str(exc))


# ═══════════════════════════════════════════════════════════════════════
#  Routes – Fusion
# ═══════════════════════════════════════════════════════════════════════


@app.post("/v1/fusion/triage", response_model=FusionResponse)
async def fusion_triage(req: FusionRequest) -> FusionResponse:
    _require(state.fusion, "fusion")
    t0 = time.monotonic()
    try:
        inputs = {
            "text_embedding": np.array(req.text_embedding, dtype=np.float32),
            "vision_embedding": np.array(req.vision_embedding, dtype=np.float32),
            "audio_embedding": np.array(req.audio_embedding, dtype=np.float32),
            "guardrail_vector": np.array(req.guardrail_vector, dtype=np.float32),
        }
        result = state.fusion.predict(inputs)
        metrics.record((time.monotonic() - t0) * 1000)
        return FusionResponse(
            triage_level=result.triage_level,
            confidence=result.confidence,
            probabilities=result.probabilities,
        )
    except Exception as exc:
        metrics.record((time.monotonic() - t0) * 1000, error=True)
        raise HTTPException(status_code=500, detail=str(exc))


# ═══════════════════════════════════════════════════════════════════════
#  Routes – Health & Metrics
# ═══════════════════════════════════════════════════════════════════════


@app.get("/health", response_model=HealthResponse)
@app.get("/healthz", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", models_loaded=state.loaded())


@app.get("/readyz")
async def readyz() -> dict[str, str]:
    loaded = state.loaded()
    if not any(loaded.values()):
        raise HTTPException(status_code=503, detail="No models loaded")
    return {"status": "ready"}


@app.get("/metrics")
async def get_metrics() -> dict[str, Any]:
    snapshot = metrics.snapshot()
    batcher_stats: dict[str, Any] = {}
    for name, batcher in [
        ("intent", state.intent_batcher),
        ("ner", state.ner_batcher),
        ("vision", state.vision_batcher),
    ]:
        if batcher:
            batcher_stats[name] = batcher.stats
    snapshot["batchers"] = batcher_stats
    return snapshot
