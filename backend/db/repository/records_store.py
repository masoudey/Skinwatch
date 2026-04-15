from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Callable

from loguru import logger
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.db.session import engine


def _now() -> datetime:
    return datetime.utcnow()


def _parse_datetime(value: Any) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        return value
    try:
        cleaned = str(value).replace("Z", "+00:00")
        return datetime.fromisoformat(cleaned)
    except (ValueError, TypeError):
        return None


def _ref_id(ref: str | None) -> str | None:
    if not ref or "/" not in ref:
        return ref
    return ref.split("/")[-1]


def _extract_condition(resource: dict[str, Any], patient_id: str) -> dict[str, Any]:
    code = (resource.get("code", {}).get("coding") or [{}])[0]
    clinical = (resource.get("clinicalStatus", {}).get("coding") or [{}])[0]
    verification = (resource.get("verificationStatus", {}).get("coding") or [{}])[0]
    category = (resource.get("category") or [{}])
    category_code = None
    if isinstance(category, list) and category:
        category_code = (category[0].get("coding") or [{}])[0].get("code")
    return {
        "id": resource.get("id") or f"cond_{uuid.uuid4().hex[:12]}",
        "patient_id": patient_id,
        "encounter_id": _ref_id(resource.get("encounter", {}).get("reference")) if resource.get("encounter") else None,
        "code": code.get("code"),
        "display": code.get("display"),
        "clinical_status": clinical.get("code"),
        "verification_status": verification.get("code"),
        "category": category_code,
        "onset_at": _parse_datetime(resource.get("onsetDateTime") or resource.get("onsetPeriod", {}).get("start")),
        "recorded_at": _parse_datetime(resource.get("recordedDate")),
        "resource_jsonb": resource,
    }


def _extract_medication_statement(resource: dict[str, Any], patient_id: str) -> dict[str, Any]:
    code = (resource.get("medicationCodeableConcept", {}).get("coding") or [{}])[0]
    return {
        "id": resource.get("id") or f"med_{uuid.uuid4().hex[:12]}",
        "patient_id": patient_id,
        "encounter_id": _ref_id(resource.get("context", {}).get("reference")) if resource.get("context") else None,
        "code": code.get("code"),
        "display": code.get("display"),
        "status": resource.get("status"),
        "category": None,  # extend when category provided
        "effective_at": _parse_datetime(resource.get("effectiveDateTime") or resource.get("effectivePeriod", {}).get("start")),
        "recorded_at": _parse_datetime(resource.get("dateAsserted") or resource.get("recordedOn")),
        "resource_jsonb": resource,
    }


def _extract_observation(resource: dict[str, Any], patient_id: str) -> dict[str, Any]:
    code = (resource.get("code", {}).get("coding") or [{}])[0]
    category = (resource.get("category") or [{}])
    category_code = None
    if isinstance(category, list) and category:
        category_code = (category[0].get("coding") or [{}])[0].get("code")
    value_str = ""
    if "valueQuantity" in resource:
        val = resource["valueQuantity"]
        value_str = f"{val.get('value')} {val.get('unit', '')}".strip()
    elif "valueString" in resource:
        value_str = resource["valueString"]
    return {
        "id": resource.get("id") or f"obs_{uuid.uuid4().hex[:12]}",
        "patient_id": patient_id,
        "encounter_id": _ref_id(resource.get("encounter", {}).get("reference")) if resource.get("encounter") else None,
        "code": code.get("code"),
        "display": code.get("display"),
        "status": resource.get("status"),
        "category": category_code,
        "effective_at": _parse_datetime(resource.get("effectiveDateTime") or resource.get("effectivePeriod", {}).get("start")),
        "issued_at": _parse_datetime(resource.get("issued")),
        "value": value_str,
        "resource_jsonb": resource,
    }


def _extract_allergy(resource: dict[str, Any], patient_id: str) -> dict[str, Any]:
    code = (resource.get("code", {}).get("coding") or [{}])[0]
    clinical = (resource.get("clinicalStatus", {}).get("coding") or [{}])[0]
    verification = (resource.get("verificationStatus", {}).get("coding") or [{}])[0]
    category = (resource.get("category") or [None])
    category_val = category[0] if isinstance(category, list) and category else None
    return {
        "id": resource.get("id") or f"allergy_{uuid.uuid4().hex[:12]}",
        "patient_id": patient_id,
        "encounter_id": _ref_id(resource.get("encounter", {}).get("reference")) if resource.get("encounter") else None,
        "code": code.get("code"),
        "display": code.get("display"),
        "clinical_status": clinical.get("code"),
        "verification_status": verification.get("code"),
        "category": category_val,
        "recorded_at": _parse_datetime(resource.get("recordedDate")),
        "resource_jsonb": resource,
    }


def _upsert_generic(conn, resource_id: str, patient_id: str, resource_type: str, resource: dict[str, Any], indexed_at: datetime):
    query = text(
        """
        INSERT INTO medical_records_resources (id, patient_id, resource_type, resource_jsonb, indexed_at)
        VALUES (:id, :patient_id, :resource_type, :resource::jsonb, :indexed_at)
        ON CONFLICT (id)
        DO UPDATE SET resource_jsonb = EXCLUDED.resource_jsonb, indexed_at = EXCLUDED.indexed_at
        """
    )
    conn.execute(
        query,
        {
            "id": resource_id,
            "patient_id": patient_id,
            "resource_type": resource_type,
            "resource": resource,
            "indexed_at": indexed_at,
        },
    )


def _upsert_typed(conn, table: str, payload: dict[str, Any], datetime_fields: list[str]):
    for field in datetime_fields:
        if payload.get(field) and isinstance(payload[field], datetime):
            payload[field] = payload[field]
    cols = ", ".join(payload.keys())
    params = ", ".join(f":{k}" for k in payload.keys())
    updates = ", ".join(f"{k} = EXCLUDED.{k}" for k in payload.keys() if k not in {"id"})
    stmt = text(
        f"""
        INSERT INTO {table} ({cols})
        VALUES ({params})
        ON CONFLICT (id) DO UPDATE SET {updates}
        """
    )
    conn.execute(stmt, payload)


TypedExtractor = Callable[[dict[str, Any], str], dict[str, Any]]

SPECIALIZED: dict[str, tuple[str, TypedExtractor, list[str]]] = {
    "Condition": ("medical_records_conditions", _extract_condition, ["onset_at", "recorded_at"]),
    "MedicationStatement": ("medical_records_medication_statements", _extract_medication_statement, ["effective_at", "recorded_at"]),
    "Observation": ("medical_records_observations", _extract_observation, ["effective_at", "issued_at"]),
    "AllergyIntolerance": ("medical_records_allergy_intolerances", _extract_allergy, ["recorded_at"]),
}

FILTER_FIELDS: dict[str, set[str]] = {
    "Condition": {"code", "clinical_status", "verification_status", "category"},
    "MedicationStatement": {"code", "status", "category"},
    "Observation": {"code", "status", "category"},
    "AllergyIntolerance": {"code", "clinical_status", "verification_status", "category"},
}


def upsert_resource(resource_type: str, patient_id: str, resource: dict[str, Any]) -> dict[str, Any]:
    indexed_at = _now()
    resource_id = resource.get("id") or f"medical_records_{uuid.uuid4().hex[:12]}"
    payload = {
        "id": resource_id,
        "patient_id": patient_id,
        "resource_type": resource_type,
        "resource": resource,
        "indexed_at": indexed_at,
    }

    try:
        with engine.begin() as conn:
            _upsert_generic(conn, resource_id, patient_id, resource_type, resource, indexed_at)
            if resource_type in SPECIALIZED:
                table, extractor, dt_fields = SPECIALIZED[resource_type]
                typed_payload = extractor(resource, patient_id)
                typed_payload["indexed_at"] = indexed_at
                _upsert_typed(conn, table, typed_payload, dt_fields)
    except SQLAlchemyError as exc:  # pragma: no cover - relies on external DB
        logger.warning("Medical records upsert failed: {}", exc)
    return payload


def _query_generic(resource_type: str, patient_id: str | None, filters: dict[str, Any]) -> list[dict[str, Any]]:
    clauses = ["resource_type = :resource_type"]
    params: dict[str, Any] = {"resource_type": resource_type}
    if patient_id:
        clauses.append("patient_id = :patient_id")
        params["patient_id"] = patient_id
    for idx, (key, value) in enumerate(filters.items()):
        param_key = f"filter_{idx}"
        clauses.append(f"resource_jsonb ->> '{key}' = :{param_key}")
        params[param_key] = str(value)
    query = text(
        "SELECT resource_jsonb FROM medical_records_resources WHERE " + " AND ".join(clauses) + " ORDER BY indexed_at DESC LIMIT 100"
    )
    with engine.begin() as conn:
        rows = conn.execute(query, params)
        return [row[0] for row in rows]


def _query_typed(table: str, patient_id: str | None, allowed_fields: set[str], order_by: str = "indexed_at DESC", filters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    filters = filters or {}
    clauses = []
    params: dict[str, Any] = {}
    if patient_id:
        clauses.append("patient_id = :patient_id")
        params["patient_id"] = patient_id
    for idx, (key, value) in enumerate(filters.items()):
        if key not in allowed_fields:
            logger.warning("Ignoring unsupported filter '{}' for table {}", key, table)
            continue
        param_key = f"filter_{idx}"
        clauses.append(f"{key} = :{param_key}")
        params[param_key] = value
    where_clause = "WHERE " + " AND ".join(clauses) if clauses else ""
    query = text(f"SELECT resource_jsonb FROM {table} {where_clause} ORDER BY {order_by} LIMIT 100")
    with engine.begin() as conn:
        rows = conn.execute(query, params)
        return [row[0] for row in rows]


def query_resources(resource_type: str, patient_id: str | None = None, filters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    filters = filters or {}
    try:
        if resource_type in SPECIALIZED:
            table, _, _ = SPECIALIZED[resource_type]
            allowed = FILTER_FIELDS.get(resource_type, set())
            return _query_typed(table, patient_id, allowed_fields=allowed, filters=filters)
        return _query_generic(resource_type, patient_id, filters)
    except SQLAlchemyError as exc:  # pragma: no cover - relies on external DB
        logger.warning("Medical records query failed: {}", exc)
        return []
