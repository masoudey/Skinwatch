"""LangSmith tracing helpers for LangGraph/LangChain runs."""

from __future__ import annotations

import os
from typing import Any

from loguru import logger

from backend.api.app.settings import get_settings


def _set_env() -> None:
    settings = get_settings()
    if settings.langsmith_tracing:
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    if settings.langsmith_api_key:
        os.environ.setdefault("LANGCHAIN_API_KEY", settings.langsmith_api_key)
    if settings.langsmith_project:
        os.environ.setdefault("LANGCHAIN_PROJECT", settings.langsmith_project)
    if settings.langsmith_endpoint:
        os.environ.setdefault("LANGCHAIN_ENDPOINT", settings.langsmith_endpoint)


def build_langsmith_config() -> dict[str, Any] | None:
    settings = get_settings()
    if not settings.langsmith_tracing:
        return None

    _set_env()

    try:
        from langchain.callbacks.tracers import LangChainTracer
    except Exception as exc:  # pragma: no cover - optional dependency
        logger.warning("LangSmith tracing unavailable: {}", exc)
        return None

    project = settings.langsmith_project or "SkinWatch"
    try:
        tracer = LangChainTracer(project_name=project)
    except TypeError:
        tracer = LangChainTracer()

    return {
        "callbacks": [tracer],
        "tags": ["langgraph", "skinwatch"],
    }
