from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[3]
GUIDELINE_DIR = ROOT_DIR / "knowledge" / "sources" / "dermatology_guides"
SCHEMA_DIR = ROOT_DIR / "backend" / "agent" / "planner" / "schemas"
MANIFEST_DIR = ROOT_DIR / "backend" / "mcp" / "manifests"


def _safe_read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def list_resources() -> list[dict[str, Any]]:
    resources: list[dict[str, Any]] = [
        {
            "uri": "manifest://tool_manifest",
            "mime_type": "application/json",
            "title": "MCP Tool Manifest",
            "description": "Tool catalog exposed by MCP",
        },
        {
            "uri": "manifest://tool_permissions",
            "mime_type": "application/yaml",
            "title": "MCP Tool Permissions",
            "description": "Scope and approval policies for MCP tools",
        },
    ]

    for schema_path in sorted(SCHEMA_DIR.glob("*.json")):
        resources.append(
            {
                "uri": f"schema://{schema_path.name}",
                "mime_type": "application/json",
                "title": schema_path.stem,
                "description": f"Planner schema: {schema_path.name}",
            }
        )

    for guide in sorted(GUIDELINE_DIR.rglob("*.md")):
        rel = guide.relative_to(GUIDELINE_DIR)
        resources.append(
            {
                "uri": f"guideline://{rel.as_posix()}",
                "mime_type": "text/markdown",
                "title": guide.stem.replace("_", " ").title(),
                "description": f"Guideline source: {rel.as_posix()}",
            }
        )
    return resources


def read_resource(uri: str) -> dict[str, Any]:
    if uri == "manifest://tool_manifest":
        path = MANIFEST_DIR / "tool_manifest.json"
        return {"uri": uri, "mime_type": "application/json", "content": json.loads(_safe_read(path))}
    if uri == "manifest://tool_permissions":
        path = MANIFEST_DIR / "tool_permissions.yaml"
        return {"uri": uri, "mime_type": "application/yaml", "content": _safe_read(path)}

    if uri.startswith("schema://"):
        filename = uri.split("://", maxsplit=1)[1]
        path = (SCHEMA_DIR / filename).resolve()
        if path.parent != SCHEMA_DIR.resolve() or not path.exists():
            raise KeyError(f"Resource not found: {uri}")
        return {"uri": uri, "mime_type": "application/json", "content": json.loads(_safe_read(path))}

    if uri.startswith("guideline://"):
        rel = uri.split("://", maxsplit=1)[1]
        path = (GUIDELINE_DIR / rel).resolve()
        if not str(path).startswith(str(GUIDELINE_DIR.resolve())) or not path.exists():
            raise KeyError(f"Resource not found: {uri}")
        return {"uri": uri, "mime_type": "text/markdown", "content": _safe_read(path)}

    raise KeyError(f"Resource not found: {uri}")
