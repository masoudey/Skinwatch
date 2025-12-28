from __future__ import annotations

from typing import Any

import httpx
from loguru import logger

from backend.api.app.settings import get_settings

settings = get_settings()


async def transcribe(media_url: str) -> str:
    async with httpx.AsyncClient(timeout=60) as client:
        try:
            resp = await client.post(settings.whisper_url, json={"audio": media_url})
            resp.raise_for_status()
            data: Any = resp.json()
            return data.get("text", "")
        except httpx.HTTPError as exc:  # pragma: no cover - network
            logger.warning("ASR failed: {}", exc)
            return ""
