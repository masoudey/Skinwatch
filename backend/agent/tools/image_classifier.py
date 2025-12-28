from __future__ import annotations

from typing import Any

import httpx
from loguru import logger

from backend.api.app.settings import get_settings

settings = get_settings()


def _normalize_response(data: Any) -> dict[str, Any]:
    if isinstance(data, dict):
        data.setdefault("kind", "classification")
        return data
    return {"kind": "classification", "raw": data}


async def classify(media_url: str) -> dict[str, Any]:
    if not settings.image_classifier_url:
        return {}
    payload = {"image": media_url}
    async with httpx.AsyncClient(timeout=30) as client:
        try:
            resp = await client.post(settings.image_classifier_url, json=payload)
            resp.raise_for_status()
            return _normalize_response(resp.json())
        except httpx.HTTPError as exc:  # pragma: no cover - external HTTP
            logger.warning("Image classification failed: {}", exc)
            return {}
