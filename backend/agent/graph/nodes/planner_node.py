from __future__ import annotations

import asyncio

from typing import Any

from backend.agent.graph.state import GraphState
from backend.agent.tools import interaction_tools as llm_generate
from backend.agent.tools import medication_tools


CLARIFY_MAX_QUESTIONS = 3


def _has_media(state: GraphState) -> bool:
    request = state.get("request")
    if state.get("image_url") or state.get("audio_url"):
        return True
    if request and (getattr(request, "media_ids", None) or getattr(request, "audio_id", None)):
        return True
    return False


def _clarification_questions(intent: str, entities: dict[str, Any], has_media: bool) -> list[str]:
    questions: list[str] = []

    if intent in {"triage", "needs_clarification", "symptom_log", "careplan_question", "other"}:
        if not entities.get("symptom"):
            questions.append("What symptom are you noticing (itching, rash, pain, redness, blisters)?")
        if not entities.get("body_location"):
            questions.append("Where on your body is it located?")
        if not (entities.get("duration") or entities.get("onset_date")):
            questions.append("How long has this been going on?")
        if not entities.get("severity"):
            questions.append("How severe is it (mild, moderate, or severe)?")

    if intent == "medication_update":
        if not entities.get("medication_name"):
            questions.append("Which medication or cream are you using?")
        if not entities.get("dose"):
            questions.append("What dose or amount are you using?")
        if not entities.get("frequency"):
            questions.append("How often do you use it (e.g., once or twice daily)?")
        if not entities.get("last_intake"):
            questions.append("When was your last application or dose?")

    if intent == "reminder_update":
        if not entities.get("reminder_type"):
            questions.append("Which reminder should we update (morning or evening)?")
        if not entities.get("time_pref"):
            questions.append("What time would you like the reminder?")

    if intent == "upload_media" and not has_media:
        questions.append("Please upload a clear photo of the affected area.")

    if not has_media and len(questions) < CLARIFY_MAX_QUESTIONS:
        questions.append("If you can, upload a clear photo to help us assess it.")

    return questions[:CLARIFY_MAX_QUESTIONS]


async def intent_response(state: GraphState) -> dict[str, Any]:
    intent = state.get("nlu_intent") or "triage"
    if intent == "other":
        request = state.get("request")
        question = state.get("combined_text") or (request.symptoms_text if request else "")
        dialog_history = state.get("dialog_history") or []
        if question:
            response = await llm_generate.generate_general_answer(question, dialog_history)
            return {"response": response}
    response = {
        "triage": "HOME_CARE",
        "why": [f"Request routed to {intent} workflow."],
        "what_to_do_now": ["We will process your request and follow up on the preferred channel."],
        "watch_out": ["For new or worsening symptoms, request triage or call local services."],
        "citations": ["system:intent_routing"],
        "careplan": {"status": "draft", "summary": f"Routed intent: {intent}"},
        "guardrails": [],
    }
    return {"response": response}


async def medication_update_response(state: GraphState) -> dict[str, Any]:
    request = state.get("request")
    entities = state.get("nlu_entities") or {}
    if not request:
        response = {
            "triage": "HOME_CARE",
            "why": ["Missing patient context."],
            "what_to_do_now": ["Please try again."],
            "watch_out": [],
            "citations": ["system:error"],
            "careplan": {"status": "draft"},
            "guardrails": [],
        }
        return {"response": response}

    fields = medication_tools.extract_medication_fields(entities)
    if not (fields.get("medication_name") or fields.get("med_class")):
        questions = _clarification_questions("medication_update", entities, _has_media(state))
        response = {
            "triage": "HOME_CARE",
            "why": ["I need medication details to update your record."],
            "what_to_do_now": questions or ["Which medication or cream are you using?"],
            "watch_out": ["If you are having a reaction or worsening symptoms, seek care."],
            "citations": ["system:medication_update"],
            "careplan": {"status": "needs_clarification", "summary": "Awaiting medication details"},
            "guardrails": [],
        }
        return {"response": response}

    source_text = state.get("combined_text") or request.symptoms_text or ""
    await asyncio.to_thread(
        medication_tools.upsert_medication_statement,
        request.patient_id,
        entities,
        source_text,
    )

    follow_ups = []
    if not fields.get("dose"):
        follow_ups.append("What dose or amount are you using?")
    if not fields.get("frequency"):
        follow_ups.append("How often do you use it?")
    if not fields.get("last_intake"):
        follow_ups.append("When was your last application or dose?")

    response = {
        "triage": "HOME_CARE",
        "why": ["Medication update saved to your record."],
        "what_to_do_now": (
            ["I have logged this medication update."] + follow_ups
            if follow_ups
            else ["I have logged this medication update."]
        ),
        "watch_out": ["If you have side effects or worsening symptoms, seek medical advice."],
        "citations": ["system:medication_update"],
        "careplan": {"status": "draft", "summary": "Medication update recorded"},
        "guardrails": [],
    }
    return {"response": response}


async def clarification_response(state: GraphState) -> dict[str, Any]:
    intent = state.get("nlu_intent") or "needs_clarification"
    nlu_result = state.get("nlu_result") or {}
    raw_intent = nlu_result.get("raw_intent") or intent
    entities = state.get("nlu_entities") or {}
    questions = _clarification_questions(raw_intent, entities, _has_media(state))
    if not questions:
        questions = ["Can you share a bit more detail about your symptoms?"]
    response = {
        "triage": "HOME_CARE",
        "why": ["I need a bit more detail before I can give safe guidance."],
        "what_to_do_now": questions,
        "watch_out": ["If you develop fever, rapidly spreading rash, severe pain, or swelling, seek urgent care."],
        "citations": ["system:clarification"],
        "careplan": {"status": "needs_clarification", "summary": f"Awaiting details for intent: {raw_intent}"},
        "guardrails": [],
    }
    return {"response": response}


def emergency_response(state: GraphState) -> dict[str, Any]:
    guardrail_result = state.get("guardrail_result")
    if guardrail_result is None:
        return {
            "response": {
                "triage": "EMERGENCY",
                "why": ["Red flag triggered."],
                "what_to_do_now": [],
                "watch_out": [],
                "citations": [],
                "careplan": {"status": "draft"},
            }
        }
    return {"response": guardrail_result.to_emergency_response()}
