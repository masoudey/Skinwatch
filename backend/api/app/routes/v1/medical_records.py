import asyncio

from fastapi import APIRouter, Depends, HTTPException

from backend.api.app.deps import User, get_current_user

from backend.api.app.schemas.medical_records import MedicalRecordsQuery, MedicalRecordsResource
from backend.db.repository import records_store

router = APIRouter(dependencies=[Depends(get_current_user)])


@router.post("/{resource_type}")
async def upsert_resource(resource_type: str, payload: MedicalRecordsResource, _: User = Depends(get_current_user)):
    if resource_type != payload.resource_type:
        raise HTTPException(status_code=400, detail="Resource type mismatch")
    record = await asyncio.to_thread(records_store.upsert_resource, resource_type, payload.patient_id, payload.resource)
    return record


@router.get("/{resource_type}")
async def query_resources(resource_type: str, patient_id: str | None = None, _: User = Depends(get_current_user)):
    query = MedicalRecordsQuery(resource_type=resource_type, patient_id=patient_id)
    return await asyncio.to_thread(
        records_store.query_resources, query.resource_type, query.patient_id, query.filters
    )
