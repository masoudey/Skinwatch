from __future__ import annotations

from datetime import datetime
from typing import Any

from loguru import logger

from backend.db.repository import records_store


def _first_entity(entities: dict[str, Any], key: str) -> str | None:
    value = entities.get(key)
    if isinstance(value, list):
        for item in value:
            if isinstance(item, str) and item.strip():
                return item.strip()
            if item is not None:
                return str(item)
        return None
    if isinstance(value, str):
        value = value.strip()
        return value or None
    if value is not None:
        return str(value)
    return None


def extract_medication_fields(entities: dict[str, Any]) -> dict[str, str | None]:
    return {
        "medication_name": _first_entity(entities, "medication_name"),
        "med_class": _first_entity(entities, "med_class"),
        "dose": _first_entity(entities, "dose"),
        "frequency": _first_entity(entities, "frequency"),
        "last_intake": _first_entity(entities, "last_intake"),
    }


def _combine_parts(*parts: str | None) -> str | None:
    tokens = [p.strip() for p in parts if isinstance(p, str) and p.strip()]
    return " ".join(tokens) if tokens else None


def build_medication_statement(
    patient_id: str,
    entities: dict[str, Any],
    source_text: str | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    fields = extract_medication_fields(entities)
    med_name = fields["medication_name"] or fields["med_class"]
    if not med_name:
        return None, ["medication_name"]

    now = datetime.utcnow().isoformat()
    resource: dict[str, Any] = {
        "resourceType": "MedicationStatement",
        "status": "active",
        "subject": {"reference": f"Patient/{patient_id}"},
        "medicationCodeableConcept": {"text": med_name},
        "dateAsserted": now,
    }

    dosage_text = _combine_parts(fields["dose"], fields["frequency"])
    if dosage_text:
        resource["dosage"] = [{"text": dosage_text}]

    notes = []
    if fields["last_intake"]:
        notes.append({"text": f"Last intake: {fields['last_intake']}"})
    if source_text:
        notes.append({"text": f"Patient report: {source_text}"})
    if fields["med_class"] and fields["med_class"] != med_name:
        notes.append({"text": f"Medication class: {fields['med_class']}"})
    if notes:
        resource["note"] = notes

    return resource, []


def upsert_medication_statement(
    patient_id: str,
    entities: dict[str, Any],
    source_text: str | None = None,
) -> dict[str, Any]:
    resource, issues = build_medication_statement(patient_id, entities, source_text)
    if not resource:
        raise ValueError(f"Missing required fields: {', '.join(issues)}")
    try:
        return records_store.upsert_resource("MedicationStatement", patient_id, resource)
    except Exception as exc:  # pragma: no cover - db dependent
        logger.warning("MedicationStatement upsert failed: {}", exc)
        raise
