from typing import Any

from fastapi import APIRouter, Depends, Header

from backend.agent.orchestrator import run as run_workflow
from backend.api.app.deps import User, get_current_user
from backend.api.app.schemas.triage import TriageRequest, TriageResponse
from backend.api.app.settings import get_settings
from backend.mcp.server import permissions
from backend.observability.metrics import record_schema_validation, timed_span

router = APIRouter(dependencies=[Depends(get_current_user)])
settings = get_settings()


@router.post("/triage", response_model=TriageResponse)
async def triage(
    request: TriageRequest,
    user: User = Depends(get_current_user),
    approval_header: str | None = Header(default=None, alias=settings.mcp_approval_header),
) -> Any:
    if not request.agent_scopes:
        request.agent_scopes = list(user.scopes)
    if permissions.approval_satisfied(approval_header):
        approved = set(request.agent_approved_tools)
        approved.update({"triage.generate", "careplan.write"})
        request.agent_approved_tools = sorted(approved)
    with timed_span():
        result = await run_workflow(request)
    required = {"triage", "why", "what_to_do_now", "watch_out", "citations", "careplan"}
    record_schema_validation(isinstance(result, dict) and required.issubset(result.keys()))
    return result
