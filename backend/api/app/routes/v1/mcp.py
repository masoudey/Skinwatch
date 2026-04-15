from __future__ import annotations

from fastapi import APIRouter, Depends, Header, HTTPException

from backend.api.app.deps import User, get_current_user

from backend.api.app.settings import get_settings
from backend.observability.metrics import record_tool_call
from backend.mcp.server import audit, permissions, prompts, registry, resources

router = APIRouter(prefix="/mcp", tags=["mcp"], dependencies=[Depends(get_current_user)])
settings = get_settings()


def _ensure_enabled() -> None:
    if not settings.enable_mcp:
        raise HTTPException(status_code=403, detail="MCP disabled in configuration")


@router.get("/tools")
def list_tools():
    _ensure_enabled()
    return {"tools": registry.toolkit.list_tools()}


@router.post("/run/{tool_name}")
async def run_tool(
    tool_name: str,
    params: dict,
    user: User = Depends(get_current_user),
    approval_header: str | None = Header(default=None, alias=settings.mcp_approval_header),
):
    _ensure_enabled()
    approval_required = False
    approved = permissions.approval_satisfied(approval_header)
    try:
        permissions.ensure_tool_scope(tool_name, user.scopes)
        approval_required = permissions.requires_approval(tool_name) or registry.toolkit.requires_approval(
            tool_name
        )
        if approval_required and not approved:
            audit.log_tool_event(
                user_sub=user.sub,
                tool_name=tool_name,
                params=params or {},
                status="approval_required",
                approved=False,
            )
            raise HTTPException(
                status_code=428,
                detail=(
                    "Tool requires approval. Retry with header "
                    f"'{settings.mcp_approval_header}: approved'."
                ),
            )
        result = await registry.toolkit.run_tool(tool_name, params or {})
        record_tool_call(True)
        audit.log_tool_event(
            user_sub=user.sub,
            tool_name=tool_name,
            params=params or {},
            status="success",
            approved=(not approval_required) or approved,
        )
    except KeyError as exc:
        record_tool_call(False)
        audit.log_tool_event(
            user_sub=user.sub,
            tool_name=tool_name,
            params=params or {},
            status="not_found",
            approved=(not approval_required) or approved,
            error=str(exc),
        )
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        record_tool_call(False)
        audit.log_tool_event(
            user_sub=user.sub,
            tool_name=tool_name,
            params=params or {},
            status="denied",
            approved=(not approval_required) or approved,
            error=str(exc),
        )
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - tool-specific runtime
        record_tool_call(False)
        audit.log_tool_event(
            user_sub=user.sub,
            tool_name=tool_name,
            params=params or {},
            status="error",
            approved=(not approval_required) or approved,
            error=str(exc),
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"tool": tool_name, "result": result}


@router.get("/resources")
def list_mcp_resources():
    _ensure_enabled()
    return {"resources": resources.list_resources()}


@router.get("/resources/read")
def read_mcp_resource(uri: str):
    _ensure_enabled()
    try:
        return resources.read_resource(uri)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/prompts")
def list_mcp_prompts():
    _ensure_enabled()
    return {"prompts": prompts.list_prompts()}


@router.post("/prompts/{prompt_name}/render")
def render_mcp_prompt(prompt_name: str, variables: dict | None = None):
    _ensure_enabled()
    try:
        return prompts.get_prompt(prompt_name, variables=variables or {})
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
