from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text

from backend.api.app.deps import User, get_current_user
from backend.db.session import engine
from backend.api.app.schemas.patient import Patient

router = APIRouter(prefix="/patients", tags=["patients"], dependencies=[Depends(get_current_user)])


@router.get("/by-external/{external_id}", response_model=Patient)
async def get_patient_by_external(external_id: str, _: User = Depends(get_current_user)) -> Patient:
    query = text(
        """
        SELECT
            id::text,
            external_id,
            name,
            age,
            gender,
            language,
            conditions,
            allergies,
            medications,
            preferred_channel,
            channel_handle,
            morning_reminder,
            evening_reminder,
            is_active
        FROM patients
        WHERE external_id = :external_id
        LIMIT 1
        """
    )

    def _fetch():
        with engine.begin() as conn:
            return conn.execute(query, {"external_id": external_id}).mappings().first()

    row = await asyncio.to_thread(_fetch)
    if not row:
        raise HTTPException(status_code=404, detail="Patient not found")
    return Patient(**row)
