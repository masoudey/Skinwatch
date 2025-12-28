from __future__ import annotations

from typing import Sequence

from backend.agent.rag.types import Passage


def format_citations(items: Sequence[Passage] | Sequence[str]) -> str:
    if not items:
        return ""

    if isinstance(items[0], str):
        return "\n".join(f"[{idx}] {src}" for idx, src in enumerate(items, start=1))

    lines = []
    for idx, passage in enumerate(items, start=1):
        if passage.url:
            lines.append(f"[{idx}] {passage.source} - {passage.url}")
        else:
            lines.append(f"[{idx}] {passage.source}")
    return "\n".join(lines)
