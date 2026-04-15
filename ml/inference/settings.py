"""Centralized settings for the inference / model-serving layer."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class InferenceSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="INFERENCE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Model artifact paths ────────────────────────────────────────────
    intent_model_path: str | None = Field(
        default=None,
        description="Path to trained intent classifier (HF or ONNX)",
    )
    ner_model_path: str | None = Field(
        default=None,
        description="Path to trained NER tagger (HF or ONNX)",
    )
    vision_model_path: str | None = Field(
        default=None,
        description="Path to trained vision classifier (HF or ONNX)",
    )
    audio_model_path: str | None = Field(
        default=None,
        description="Path to trained Whisper ASR checkpoint",
    )
    llm_model_path: str | None = Field(
        default=None,
        description="Path to fine-tuned causal LLM checkpoint",
    )
    fusion_model_path: str | None = Field(
        default=None,
        description="Path to fusion router joblib artifact",
    )

    # ── ONNX settings ──────────────────────────────────────────────────
    use_onnx: bool = Field(
        default=True,
        description="Prefer ONNX Runtime for NLU/vision if exported model exists",
    )
    onnx_intent_path: str | None = Field(default=None)
    onnx_ner_path: str | None = Field(default=None)
    onnx_vision_path: str | None = Field(default=None)

    # ── Hardware ────────────────────────────────────────────────────────
    device: str = Field(
        default="auto",
        description="Device for PyTorch inference: auto | cpu | mps | cuda",
    )
    dtype: str = Field(
        default="auto",
        description="Compute dtype: auto | fp32 | fp16 | bf16",
    )

    # ── Dynamic batching ────────────────────────────────────────────────
    batch_max_size: int = Field(
        default=32,
        description="Maximum requests to batch before dispatching",
    )
    batch_timeout_ms: int = Field(
        default=50,
        description="Maximum milliseconds to wait before flushing a partial batch",
    )

    # ── Server ──────────────────────────────────────────────────────────
    server_host: str = Field(default="0.0.0.0")
    server_port: int = Field(default=7000)
    server_workers: int = Field(default=1)

    # ── vLLM / TGI integration ─────────────────────────────────────────
    vllm_base_url: str | None = Field(
        default=None,
        description="Base URL for a running vLLM OpenAI-compatible server",
    )
    vllm_model_id: str | None = Field(
        default=None,
        description="Model id served by vLLM (e.g. meta-llama/Meta-Llama-3.1-8B-Instruct)",
    )

    # ── LLM quantization ───────────────────────────────────────────────
    llm_quantization: Literal["gptq", "awq", "bnb-4bit", "bnb-8bit"] | None = Field(
        default=None,
        description="Quantization method for local LLM loading",
    )


@lru_cache(maxsize=1)
def get_inference_settings() -> InferenceSettings:
    return InferenceSettings()
