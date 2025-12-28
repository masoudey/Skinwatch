from backend.agent.guardrails import safety_checks as guardrails


def test_red_flag_triggers_emergency():
    result = guardrails.check("chest_pain shortness_of_breath", None, {}, {})
    assert result.red_flag is True
    assert result.triage_override == "EMERGENCY"
    assert any(hit.rule_id == "chest_pain_dyspnea" for hit in result.hits)


def test_normalize_response_fills_required_fields():
    raw = {"triage": "UNKNOWN", "careplan": None, "why": []}
    normalized = guardrails.normalize_response(raw)
    assert normalized["triage"] == "HOME_CARE"
    assert normalized["why"]
    assert normalized["what_to_do_now"]
    assert normalized["watch_out"]
    assert normalized["citations"]
    assert isinstance(normalized["careplan"], dict)
