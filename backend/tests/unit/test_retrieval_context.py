from backend.api.app.schemas.triage import Questionnaire, TriageRequest
from backend.agent.rag import retriever as retrieval


def test_build_context_includes_patient_timeline():
    facts = {
        "patient_id": "p1",
        "conditions": [{"code": "hypertension"}],
        "medications": [{"code": "amlodipine"}],
        "allergies": [{"code": "penicillin"}],
        "observations": [{"code": {"text": "BP"}, "valueQuantity": {"value": 130, "unit": "mmHg"}}],
    }
    req = TriageRequest(patient_id="p1", symptoms_text="headache", media_ids=[])
    context = retrieval.build_context(facts, req, image_summary={}, asr_text=None, nlu_payload={"intent": "triage"})
    assert "patient_timeline" in context
    assert "hypertension" in context["patient_timeline"]
    assert "Medications" in context["patient_timeline"]
