from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter
from typing import Any


@dataclass
class RuntimeMetricStore:
    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=5000))
    tool_success: int = 0
    tool_total: int = 0
    schema_valid: int = 0
    schema_total: int = 0
    agent_runs_total: int = 0
    agent_runs_completed: int = 0
    agent_runs_within_budget: int = 0
    agent_step_total: int = 0
    agent_step_success: int = 0
    agent_retries: int = 0
    agent_approval_blocks: int = 0


_STORE = RuntimeMetricStore()
_LOCK = Lock()


def record_latency_ms(latency_ms: float) -> None:
    with _LOCK:
        _STORE.latencies_ms.append(float(latency_ms))


def record_tool_call(success: bool) -> None:
    with _LOCK:
        _STORE.tool_total += 1
        if success:
            _STORE.tool_success += 1


def record_schema_validation(valid: bool) -> None:
    with _LOCK:
        _STORE.schema_total += 1
        if valid:
            _STORE.schema_valid += 1


def record_agent_step(step_type: str, success: bool) -> None:
    _ = step_type  # reserved for per-step-type counters in future.
    with _LOCK:
        _STORE.agent_step_total += 1
        if success:
            _STORE.agent_step_success += 1


def record_agent_run(completed: bool, within_step_budget: bool) -> None:
    with _LOCK:
        _STORE.agent_runs_total += 1
        if completed:
            _STORE.agent_runs_completed += 1
        if within_step_budget:
            _STORE.agent_runs_within_budget += 1


def record_agent_retry() -> None:
    with _LOCK:
        _STORE.agent_retries += 1


def record_agent_approval_block() -> None:
    with _LOCK:
        _STORE.agent_approval_blocks += 1


def snapshot_metrics() -> dict[str, Any]:
    with _LOCK:
        return {
            "latencies_ms": list(_STORE.latencies_ms),
            "tool_success": _STORE.tool_success,
            "tool_total": _STORE.tool_total,
            "schema_valid": _STORE.schema_valid,
            "schema_total": _STORE.schema_total,
            "agent_runs_total": _STORE.agent_runs_total,
            "agent_runs_completed": _STORE.agent_runs_completed,
            "agent_runs_within_budget": _STORE.agent_runs_within_budget,
            "agent_step_total": _STORE.agent_step_total,
            "agent_step_success": _STORE.agent_step_success,
            "agent_retries": _STORE.agent_retries,
            "agent_approval_blocks": _STORE.agent_approval_blocks,
        }


class timed_span:
    def __init__(self) -> None:
        self._start = 0.0

    def __enter__(self):
        self._start = perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        elapsed_ms = (perf_counter() - self._start) * 1000
        record_latency_ms(elapsed_ms)
