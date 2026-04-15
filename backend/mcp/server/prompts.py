from __future__ import annotations

from pathlib import Path
from typing import Any

PROMPT_DIR = Path(__file__).resolve().parents[3] / "backend" / "agent" / "planner" / "prompts"


class _SafeFormat(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def list_prompts() -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    for path in sorted(PROMPT_DIR.glob("*.md")):
        prompts.append(
            {
                "name": path.stem,
                "uri": f"prompt://{path.stem}",
                "description": f"Planner prompt template: {path.name}",
            }
        )
    return prompts


def get_prompt(name: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
    path = (PROMPT_DIR / f"{name}.md").resolve()
    if path.parent != PROMPT_DIR.resolve() or not path.exists():
        raise KeyError(f"Prompt not found: {name}")

    template = path.read_text(encoding="utf-8")
    rendered = template.format_map(_SafeFormat(**(variables or {})))
    return {
        "name": name,
        "uri": f"prompt://{name}",
        "template": template,
        "rendered": rendered,
    }
