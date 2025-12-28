from datetime import datetime, timezone

from backend.db.repository import knowledge as fhir_store


def test_extract_condition_parses_core_fields():
    resource = {
        "id": "c1",
        "code": {"coding": [{"code": "I10", "display": "Hypertension"}]},
        "clinicalStatus": {"coding": [{"code": "active"}]},
        "verificationStatus": {"coding": [{"code": "confirmed"}]},
        "onsetDateTime": "2024-01-01T10:00:00Z",
    }
    out = fhir_store._extract_condition(resource, "p1")
    assert out["id"] == "c1"
    assert out["code"] == "I10"
    assert out["clinical_status"] == "active"
    assert out["verification_status"] == "confirmed"
    assert isinstance(out["onset_at"], datetime)


def test_extract_observation_value_and_dates():
    resource = {
        "id": "o1",
        "code": {"coding": [{"code": "BP", "display": "Blood Pressure"}]},
        "valueQuantity": {"value": 130, "unit": "mmHg"},
        "effectiveDateTime": "2024-02-02T08:30:00Z",
        "issued": "2024-02-02T09:00:00Z",
    }
    out = fhir_store._extract_observation(resource, "p1")
    assert out["value"].startswith("130")
    assert isinstance(out["effective_at"], datetime)
    assert isinstance(out["issued_at"], datetime)
