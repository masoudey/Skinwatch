from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class InMemoryCheckpointStore:
    data: dict[str, Any] = field(default_factory=dict)

    def save(self, key: str, state: dict[str, Any]) -> None:
        self.data[key] = state

    def load(self, key: str) -> dict[str, Any] | None:
        return self.data.get(key)
