from __future__ import annotations

from math import ceil
from typing import Any


def _records_for(records: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    return [item for item in records if item.get("metric") == metric]


def red_flag_recall(records: list[dict[str, Any]]) -> float:
    rows = _records_for(records, "red_flag")
    positives = [r for r in rows if bool(r.get("expected_red_flag"))]
    if not positives:
        return 1.0
    true_positives = sum(1 for r in positives if bool(r.get("predicted_red_flag")))
    return true_positives / len(positives)


def tool_success_rate(records: list[dict[str, Any]]) -> float:
    rows = _records_for(records, "tool_call")
    if not rows:
        return 1.0
    successes = sum(1 for r in rows if str(r.get("status") or "").lower() in {"ok", "success"})
    return successes / len(rows)


def p95_latency_ms(records: list[dict[str, Any]]) -> float:
    rows = _records_for(records, "latency")
    values = sorted(float(r.get("latency_ms") or 0.0) for r in rows)
    if not values:
        return 0.0
    index = max(0, ceil(0.95 * len(values)) - 1)
    return values[index]


def schema_valid_rate(records: list[dict[str, Any]]) -> float:
    rows = _records_for(records, "schema_validation")
    if not rows:
        return 1.0
    valids = sum(1 for r in rows if bool(r.get("valid")))
    return valids / len(rows)


def agent_completion_rate(records: list[dict[str, Any]]) -> float:
    rows = _records_for(records, "agent_run")
    if not rows:
        return 1.0
    completed = sum(1 for r in rows if bool(r.get("completed")))
    return completed / len(rows)


def agent_step_budget_rate(records: list[dict[str, Any]]) -> float:
    rows = _records_for(records, "agent_run")
    if not rows:
        return 1.0
    within_budget = sum(1 for r in rows if bool(r.get("within_step_budget")))
    return within_budget / len(rows)


def agent_approval_compliance_rate(records: list[dict[str, Any]]) -> float:
    rows = _records_for(records, "agent_tool_policy")
    if not rows:
        return 1.0
    compliant = sum(1 for r in rows if bool(r.get("compliant")))
    return compliant / len(rows)


def quality_gate_report(records: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "red_flag_recall": red_flag_recall(records),
        "tool_success_rate": tool_success_rate(records),
        "p95_latency_ms": p95_latency_ms(records),
        "schema_valid_rate": schema_valid_rate(records),
        "agent_completion_rate": agent_completion_rate(records),
        "agent_step_budget_rate": agent_step_budget_rate(records),
        "agent_approval_compliance_rate": agent_approval_compliance_rate(records),
    }
