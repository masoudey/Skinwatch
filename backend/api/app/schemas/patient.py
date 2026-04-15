from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class Patient(BaseModel):
    id: str
    external_id: Optional[str] = None
    name: str
    age: Optional[int] = None
    gender: Optional[str] = None
    language: Optional[str] = None
    conditions: Any = None
    allergies: Any = None
    medications: Any = None
    preferred_channel: Optional[str] = None
    channel_handle: Optional[str] = None
    morning_reminder: Optional[bool] = None
    evening_reminder: Optional[bool] = None
    is_active: bool = True


class RAGRequest(BaseModel):
    query: str
    patient_id: Optional[str] = None
    external_id: Optional[str] = None
    limit: int = Field(default=3, ge=1, le=10)


class RAGResponse(BaseModel):
    snippets: list[str]
    metadata: list[dict[str, Any]] = Field(default_factory=list)


class NotifyRequest(BaseModel):
    channel: str
    handle: str
    text: str


class NotifyResponse(BaseModel):
    status: str
    channel: str


class ChatWebhookRequest(BaseModel):
    user_id: str
    text: str
    channel: str = "web"


class NotifyWorkflowRequest(NotifyRequest):
    patient_id: str | None = None
    user_id: str | None = None
    followup_after_minutes: int = Field(default=0, ge=0, le=60 * 24)
    followup_text: str | None = None
    escalate: bool = False
    escalation_severity: str | None = None
    escalation_reason: str | None = None


class WorkflowLaunchResponse(BaseModel):
    status: str
    workflow_id: str | None = None
    run_id: str | None = None
    task_queue: str | None = None
    detail: str | None = None
