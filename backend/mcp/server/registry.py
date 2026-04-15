from __future__ import annotations

from typing import Any

from backend.agent.runtime import shared_tools


class MCPToolkit:
    def list_tools(self) -> list[dict[str, Any]]:
        return shared_tools.list_tool_descriptors()

    async def run_tool(self, tool_name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        result = await shared_tools.arun_tool(tool_name, params or {})
        return result if isinstance(result, dict) else {"result": result}

    def requires_approval(self, tool_name: str) -> bool:
        tool = shared_tools.get_tool_registry().get(tool_name)
        if not tool:
            raise KeyError(f"Tool '{tool_name}' not found")
        return tool.requires_approval


toolkit = MCPToolkit()
