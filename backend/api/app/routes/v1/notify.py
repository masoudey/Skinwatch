from __future__ import annotations

import httpx
from fastapi import APIRouter, Depends, HTTPException
from loguru import logger

from backend.api.app.settings import get_settings
from backend.api.app.deps import User, get_current_user
from backend.api.app.schemas.patient import ChatWebhookRequest, NotifyRequest, NotifyResponse

router = APIRouter(tags=["notify"], dependencies=[Depends(get_current_user)])
settings = get_settings()


@router.post("/notify", response_model=NotifyResponse)
async def notify(payload: NotifyRequest, _: User = Depends(get_current_user)) -> NotifyResponse:
    """
    Dispatch outbound notifications to the appropriate channel.
    For now we log/simulate providers; wire in Telegram/Twilio as needed.
    """
    logger.info("Dispatching notification via {} to {}: {}", payload.channel, payload.handle, payload.text)
    if payload.channel not in {"telegram", "whatsapp", "web"}:
        raise HTTPException(status_code=400, detail="Unknown channel")
    # Extend here with channel-specific integrations.
    return NotifyResponse(status="queued", channel=payload.channel)


@router.post("/webhook/n8n")
async def forward_to_n8n(payload: ChatWebhookRequest, _: User = Depends(get_current_user)):
    if not settings.n8n_webhook_url:
        raise HTTPException(status_code=503, detail="n8n webhook not configured")
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.post(settings.n8n_webhook_url, json=payload.model_dump())
    if resp.status_code >= 400:
        logger.error("n8n webhook failed: {} {}", resp.status_code, resp.text)
        raise HTTPException(status_code=502, detail="Failed to forward to n8n")
    return resp.json()
