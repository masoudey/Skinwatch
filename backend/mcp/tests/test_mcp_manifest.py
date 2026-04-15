import json
from pathlib import Path

from backend.mcp.server import prompts, resources


def test_manifest_contains_core_tools():
    path = Path("backend/mcp/manifests/tool_manifest.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    names = {tool["name"] for tool in data.get("tools", [])}
    assert {"medical_records.query", "guideline.search", "guardrails.check"} <= names


def test_resources_and_prompts_are_listed():
    listed_resources = resources.list_resources()
    listed_prompts = prompts.list_prompts()
    assert any(item["uri"] == "manifest://tool_manifest" for item in listed_resources)
    assert any(item["name"] == "system" for item in listed_prompts)
