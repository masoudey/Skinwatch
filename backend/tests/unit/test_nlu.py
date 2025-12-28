from backend.agent.nlu import get_nlu_engine


def test_intent_defaults_to_triage():
    engine = get_nlu_engine()
    result = engine.parse("I feel fever and cough")
    assert result.intent == "triage"
    assert "symptom" in result.entities


def test_intent_detects_medication_update():
    engine = get_nlu_engine()
    result = engine.parse("I missed my blood pressure pill last night")
    assert result.intent == "medication_update"
    assert result.entities
