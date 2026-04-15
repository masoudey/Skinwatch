from __future__ import annotations

from typing import Any

from backend.agent.runtime import get_runtime
from backend.api.app.schemas.triage import TriageRequest


async def run(request: TriageRequest) -> dict[str, Any]:
    runtime = get_runtime()
    return await runtime.run(request)
