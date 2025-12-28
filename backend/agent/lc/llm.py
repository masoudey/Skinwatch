from __future__ import annotations

from backend.api.app.settings import get_settings


def build_llama_cpp_llm():
    try:
        from langchain_community.llms import LlamaCpp
    except Exception as exc:  # pragma: no cover - optional
        raise RuntimeError("LangChain LlamaCpp is not available") from exc

    settings = get_settings()
    if not settings.langchain_llamacpp_model_path:
        raise ValueError("LANGCHAIN_LLAMACPP_MODEL_PATH is not configured")

    return LlamaCpp(
        model_path=settings.langchain_llamacpp_model_path,
        n_ctx=settings.langchain_llamacpp_n_ctx,
        n_gpu_layers=settings.langchain_llamacpp_n_gpu_layers,
        temperature=0.2,
        verbose=False,
    )
