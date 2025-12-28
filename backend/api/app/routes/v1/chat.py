from typing import Any

from fastapi import APIRouter, Depends

from backend.agent.orchestrator import run as run_workflow
from backend.api.app.deps import User, get_current_user
from backend.api.app.schemas.triage import TriageRequest, TriageResponse

router = APIRouter(dependencies=[Depends(get_current_user)])


@router.post("/triage", response_model=TriageResponse)
async def triage(request: TriageRequest, _: User = Depends(get_current_user)) -> Any:
    return await run_workflow(request)
