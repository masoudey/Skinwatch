from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

TriageLevel = Literal["EMERGENCY", "URGENT_TODAY", "GP_24_72H", "HOME_CARE"]


class QuestionnaireAnswer(BaseModel):
    code: str
    answer: str | int | float | bool


class Questionnaire(BaseModel):
    items: list[QuestionnaireAnswer] = Field(default_factory=list)


class TriageRequest(BaseModel):
    patient_id: str
    symptoms_text: str
    media_ids: list[str] = Field(default_factory=list)
    audio_id: str | None = None
    questionnaire: Questionnaire | None = None
    agent_session_id: str | None = None
    agent_scopes: list[str] = Field(default_factory=list)
    agent_approved_tools: list[str] = Field(default_factory=list)


class CarePlan(BaseModel):
    plan_id: str
    plan_jsonb: dict[str, Any]
    status: str = "draft"


class GuardrailFinding(BaseModel):
    rule_id: str
    outcome: str
    triage: TriageLevel | None = None
    message: str


class TriageResponse(BaseModel):
    triage: TriageLevel
    why: list[str]
    what_to_do_now: list[str]
    watch_out: list[str]
    citations: list[str]
    careplan: dict[str, Any]
    guardrails: list[GuardrailFinding] = Field(default_factory=list)
    careplan_id: str | None = None
    generated_at: datetime = Field(default_factory=datetime.utcnow)
