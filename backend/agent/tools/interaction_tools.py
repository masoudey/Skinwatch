from __future__ import annotations

import json
from typing import Any

import httpx
from loguru import logger
from openai import OpenAI

from backend.api.app.settings import get_settings
from backend.agent.rag import retriever as retrieval
settings = get_settings()
_openai_client: OpenAI | None = None

TRIAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "triage": {"type": "string"},
        "why": {"type": "array", "items": {"type": "string"}},
        "what_to_do_now": {"type": "array", "items": {"type": "string"}},
        "watch_out": {"type": "array", "items": {"type": "string"}},
        "citations": {"type": "array", "items": {"type": "string"}},
        "careplan": {"type": "object"},
    },
    "required": ["triage", "why", "what_to_do_now", "watch_out", "citations", "careplan"],
}


def _get_client() -> OpenAI:
    global _openai_client
    if _openai_client:
        return _openai_client
    _openai_client = OpenAI(api_key=settings.openai_api_key or "none", base_url=settings.openai_base_url or settings.llm_url)
    return _openai_client


def _build_messages(context: dict[str, Any]) -> list[dict[str, str]]:
    guidelines = context.get("guidelines") or []
    fusion_text = context.get("fusion_text") or context.get("symptoms_text", "")
    guideline_block = "\n\n".join(
        f"[{idx+1}] {g.get('title','')}: {g.get('content','')}" for idx, g in enumerate(guidelines)
    )
    patient_timeline = context.get("patient_timeline", "")
    image_summary = context.get("image_summary", {})
    audio_summary = context.get("audio_summary", "")
    nlu = context.get("nlu", {})
    dialog_history = context.get("dialog_history", [])

    history_block = ""
    if dialog_history:
        history_lines = []
        for turn in dialog_history:
            history_lines.append(f"Patient: {turn.get('user_message','')}")
            if turn.get("assistant_reply"):
                history_lines.append(f"Assistant: {turn['assistant_reply']}")
        history_block = "\n".join(history_lines)

    system = (
        "You are SkinWatch, a safety-first clinical assistant.\n"
        "Return JSON only with fields: triage, why, what_to_do_now, watch_out, citations, careplan.\n"
        "Triage levels: EMERGENCY, URGENT_TODAY, GP_24_72H, HOME_CARE.\n"
        "Use guideline snippets, patient facts, NLU entities, image/audio summaries. "
        "If context is insufficient, say so and recommend escalation when appropriate.\n"
        "Cite sources like [1], [2] from the guideline block."
    )

    user = (
        f"Patient timeline: {patient_timeline}\n"
        f"Symptoms (fused): {fusion_text}\n"
        f"NLU: {json.dumps(nlu)}\n"
        f"Image summary: {json.dumps(image_summary)}\n"
        f"Audio summary: {audio_summary}\n"
        f"Dialog history:\n{history_block}\n"
        f"Guidelines:\n{guideline_block}\n"
        f"Retrieved context:\n{context.get('retrieval_context', {}).get('context','')}\n"
        f"Retrieved sources: {context.get('retrieval_context', {}).get('sources', [])}\n"
        "Respond with the JSON schema above."
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]



def _build_general_messages(question: str, dialog_history: list[dict[str, Any]] | None = None) -> list[dict[str, str]]:
    history_block = ""
    if dialog_history:
        history_lines = []
        for turn in dialog_history:
            history_lines.append(f"Patient: {turn.get('user_message','')}")
            if turn.get("assistant_reply"):
                history_lines.append(f"Assistant: {turn['assistant_reply']}")
        history_block = "\n".join(history_lines)

    system = (
        "You are SkinWatch, a general health and skincare assistant. "
        "Provide general, non-diagnostic information. "
        "If the question is medical, encourage professional evaluation when appropriate. "
        "If the question is unrelated to health, answer briefly and neutrally. "
        "Return JSON only with fields: triage, why, what_to_do_now, watch_out, citations, careplan. "
        "Triage levels: EMERGENCY, URGENT_TODAY, GP_24_72H, HOME_CARE. "
        "Default to HOME_CARE unless the user describes urgent or red-flag symptoms."
    )

    user = (
        f"Question: {question}\n"
        f"Dialog history:\n{history_block}\n"
        "Respond with the JSON schema above."
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

async def generate_triage(context: dict[str, Any], schema: dict[str, Any] | None = None) -> dict[str, Any]:
    _ = schema  # kept for compatibility; we rely on vLLM/OpenAI chat response
    # Ensure retrieval context is present; if not, build it here.
    query_text = context.get("fusion_text") or context.get("symptoms_text") or ""
    if query_text and "retrieval_context" not in context:
        context["retrieval_context"] = retrieval.build_retrieval_context(query_text, limit=6)

    messages = _build_messages(context)
    payload = {
        "model": settings.llm_model_id,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 512,
        "response_format": {"type": "json_object"},
    }

    # Preferred: OpenAI-compatible client (vLLM/TGI) if API key is set
    if settings.openai_api_key:
        try:
            client = _get_client()
            resp = client.chat.completions.create(**payload)
            content = resp.choices[0].message.content
            return json.loads(content)
        except Exception as exc:  # pragma: no cover - external HTTP
            logger.error("OpenAI-compatible LLM call failed: {}", exc)

    # Fallback: plain HTTP POST to llm_url
    async with httpx.AsyncClient(timeout=90) as client:
        try:
            resp = await client.post(settings.llm_url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and "choices" in data:
                content = data["choices"][0]["message"]["content"]
                return json.loads(content)
            if isinstance(data, str):
                return json.loads(data)
            return data
        except (httpx.HTTPError, json.JSONDecodeError, KeyError) as exc:  # pragma: no cover - network
            logger.error("LLM generation failed: {}", exc)
            return {
                "triage": "HOME_CARE",
                "why": ["LLM unavailable, returning fallback advice."],
                "what_to_do_now": ["Monitor symptoms and contact a clinician if they worsen."],
                "watch_out": ["Seek urgent care if new red-flag symptoms appear."],
                "citations": ["system:fallback"],
                "careplan": {"status": "draft", "summary": "LLM fallback"},
            }

async def generate_general_answer(question: str, dialog_history: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    messages = _build_general_messages(question, dialog_history)
    payload = {
        "model": settings.llm_model_id,
        "messages": messages,
        "temperature": 0.4,
        "max_tokens": 512,
        "response_format": {"type": "json_object"},
    }

    if settings.openai_api_key:
        try:
            client = _get_client()
            resp = client.chat.completions.create(**payload)
            content = resp.choices[0].message.content
            return json.loads(content)
        except Exception as exc:  # pragma: no cover - external HTTP
            logger.error("OpenAI-compatible LLM call failed: {}", exc)

    async with httpx.AsyncClient(timeout=90) as client:
        try:
            resp = await client.post(settings.llm_url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and "choices" in data:
                content = data["choices"][0]["message"]["content"]
                return json.loads(content)
            if isinstance(data, str):
                return json.loads(data)
            return data
        except (httpx.HTTPError, json.JSONDecodeError, KeyError) as exc:  # pragma: no cover - network
            logger.error("General LLM answer failed: {}", exc)
            return {
                "triage": "HOME_CARE",
                "why": ["General response unavailable."],
                "what_to_do_now": ["Please clarify your question or provide more details."],
                "watch_out": ["If you have urgent symptoms, seek local medical care."],
                "citations": ["system:general_fallback"],
                "careplan": {"status": "draft", "summary": "General fallback"},
                "guardrails": [],
            }

