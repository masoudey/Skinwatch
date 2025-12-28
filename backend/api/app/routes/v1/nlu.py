from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.api.app.deps import User, get_current_user
from backend.agent.nlu import get_nlu_engine

router = APIRouter(prefix="/nlu", tags=["nlu"], dependencies=[Depends(get_current_user)])


@router.post("/parse")
async def parse(payload: dict, user: User = Depends(get_current_user)):
    text = str(payload.get("text") or "")
    engine = get_nlu_engine()
    result = engine.parse(text)
    engine.log(payload.get("patient_id"), text, result.to_dict(), source="api")
    return {"user": user.sub, "result": result.to_dict()}
