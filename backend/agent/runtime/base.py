from __future__ import annotations

from typing import Any, Protocol

from backend.api.app.schemas.triage import TriageRequest


class AgentRuntime(Protocol):
    async def run(self, request: TriageRequest) -> dict[str, Any]:
        """Execute triage for a request and return the response payload."""
