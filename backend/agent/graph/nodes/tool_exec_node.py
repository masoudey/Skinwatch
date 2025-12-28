from __future__ import annotations

import asyncio
from typing import Any

from backend.agent.graph.state import GraphState
from backend.agent.tools import audio_tools as asr
from backend.agent.tools import image_tools as image_describer
from backend.agent.tools import image_classifier
from backend.agent.tools import interaction_tools as llm_generate
from backend.db.repository import media as media_store


async def extract_media(state: GraphState) -> dict[str, Any]:
    request = state["request"]
    image_url = media_store.get_media_url(request.media_ids[0]) if request.media_ids else None
    audio_url = media_store.get_media_url(request.audio_id) if request.audio_id else None

    tasks = []
    if image_url:
        tasks.append(image_describer.describe(image_url))
        tasks.append(image_classifier.classify(image_url))
    if audio_url:
        tasks.append(asr.transcribe(audio_url))

    results = await asyncio.gather(*tasks, return_exceptions=True) if tasks else []
    image_summary = {"findings": "", "quality": {}}
    classification = None
    for res in results:
        if isinstance(res, dict):
            if res.get("kind") == "classification":
                classification = res
            else:
                image_summary = res
    if classification:
        image_summary = {**image_summary, "classification": classification}
    asr_text = next((res for res in results if isinstance(res, str)), None)
    combined_text = " ".join(filter(None, [request.symptoms_text, asr_text]))
    return {
        "image_url": image_url,
        "audio_url": audio_url,
        "image_summary": image_summary,
        "asr_text": asr_text,
        "combined_text": combined_text,
    }


async def generate_response(state: GraphState) -> dict[str, Any]:
    context = state.get("context") or {}
    response = await llm_generate.generate_triage(context)
    return {"response": response}
