from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from backend.api.app.settings import get_settings

_PERMISSIONS_PATH = Path(__file__).resolve().parents[1] / "manifests" / "tool_permissions.yaml"


@dataclass(frozen=True)
class ToolPolicy:
    scopes: tuple[str, ...]
    require_approval: bool


@lru_cache(maxsize=1)
def _load_permissions() -> dict[str, Any]:
    if not _PERMISSIONS_PATH.exists():
        return {}
    with _PERMISSIONS_PATH.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp) or {}


def _normalize_scopes(value: Any) -> tuple[str, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(str(item).strip() for item in value if str(item).strip())
    return ()


def policy_for_tool(tool_name: str) -> ToolPolicy:
    config = _load_permissions()
    default = config.get("default") or {}
    tool_cfg = (config.get("tools") or {}).get(tool_name) or {}

    scopes = _normalize_scopes(tool_cfg.get("scopes") or default.get("scopes"))
    require_approval = bool(
        tool_cfg.get("require_approval", default.get("require_approval", False))
    )
    if get_settings().mcp_require_approval:
        require_approval = require_approval or bool(tool_cfg.get("high_risk", False))
    return ToolPolicy(scopes=scopes, require_approval=require_approval)


def ensure_tool_scope(tool_name: str, user_scopes: list[str]) -> None:
    policy = policy_for_tool(tool_name)
    if not policy.scopes:
        return

    normalized = {scope.strip().lower() for scope in user_scopes if scope}
    if "admin" in normalized:
        return

    allowed = {scope.strip().lower() for scope in policy.scopes}
    if normalized.intersection(allowed):
        return
    raise PermissionError(f"Missing required scope for tool '{tool_name}'")


def requires_approval(tool_name: str) -> bool:
    return policy_for_tool(tool_name).require_approval


def approval_satisfied(header_value: str | None) -> bool:
    normalized = (header_value or "").strip().lower()
    return normalized in {"approved", "true", "1", "yes"}
