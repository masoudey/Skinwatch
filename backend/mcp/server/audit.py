from __future__ import annotations

from typing import Any

from loguru import logger

from backend.db.repository import automation as automation_repo


def log_tool_event(
    *,
    user_sub: str,
    tool_name: str,
    params: dict[str, Any],
    status: str,
    approved: bool,
    error: str | None = None,
) -> None:
    payload = {
        "user_sub": user_sub,
        "tool_name": tool_name,
        "approved": approved,
        "params": params,
    }
    try:
        automation_repo.log_run(
            workflow_name=f"mcp:{tool_name}",
            status=status,
            payload=payload,
            error=error,
        )
    except Exception as exc:  # pragma: no cover - DB optional in local setups
        logger.warning("Failed to write MCP audit log: {}", exc)
