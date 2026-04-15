from __future__ import annotations

from typing import Any

from backend.mcp.server import prompts, resources
from backend.mcp.server.registry import toolkit


def describe_server() -> dict[str, Any]:
    return {
        "tools": toolkit.list_tools(),
        "resources": resources.list_resources(),
        "prompts": prompts.list_prompts(),
    }
