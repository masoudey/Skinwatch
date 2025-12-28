from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from backend.api.app.deps import User, get_current_user

from backend.api.app.settings import get_settings
from backend.mcp.server import registry as toolkit

router = APIRouter(prefix="/mcp", tags=["mcp"], dependencies=[Depends(get_current_user)])
settings = get_settings()


def _ensure_enabled() -> None:
    if not settings.enable_mcp:
        raise HTTPException(status_code=403, detail="MCP disabled in configuration")


@router.get("/tools")
def list_tools():
    _ensure_enabled()
    return {"tools": toolkit.list_tools()}


@router.post("/run/{tool_name}")
def run_tool(tool_name: str, params: dict):
    _ensure_enabled()
    try:
        result = toolkit.run_tool(tool_name, params or {})
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - tool-specific runtime
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"tool": tool_name, "result": result}
