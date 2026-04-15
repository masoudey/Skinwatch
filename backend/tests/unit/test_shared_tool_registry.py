from backend.agent.runtime.shared_tools import get_tool_registry
from backend.mcp.server.registry import toolkit


def test_mcp_uses_shared_tool_registry():
    shared_names = set(get_tool_registry().keys())
    mcp_names = {tool["name"] for tool in toolkit.list_tools()}
    assert mcp_names == shared_names
