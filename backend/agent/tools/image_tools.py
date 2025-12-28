from __future__ import annotations

from typing import Any

import httpx
from loguru import logger

from backend.api.app.settings import get_settings

settings = get_settings()

PROMPT = (
    "You are a medical image describer (non-diagnostic). Describe visible attributes only (color, size, swelling, discharge). "
    "No diagnoses. Max 60 words. Return JSON with findings + quality flags."
)


async def describe(media_url: str) -> dict[str, Any]:
    payload = {"image": media_url, "prompt": PROMPT}
    async with httpx.AsyncClient(timeout=30) as client:
        try:
            resp = await client.post(settings.vlm_url, json=payload)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as exc:  # pragma: no cover - external HTTP
            logger.warning("Image description failed: {}", exc)
            return {"findings": "Image unavailable", "quality": {}}
