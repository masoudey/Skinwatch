from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from backend.eval import metrics

DEFAULT_DATASET = Path("backend/eval/datasets/quality_gate_cases.jsonl")
DEFAULT_REPORT_OUT = Path("backend/eval/reports/quality_gate_report.json")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _thresholds_from_args(args: argparse.Namespace) -> dict[str, float]:
    return {
        "red_flag_recall": args.min_red_flag_recall,
        "tool_success_rate": args.min_tool_success_rate,
        "p95_latency_ms": args.max_p95_latency_ms,
        "schema_valid_rate": args.min_schema_valid_rate,
        "agent_completion_rate": args.min_agent_completion_rate,
        "agent_step_budget_rate": args.min_agent_step_budget_rate,
        "agent_approval_compliance_rate": args.min_agent_approval_compliance_rate,
    }


def _passes(report: dict[str, float], thresholds: dict[str, float]) -> bool:
    return all(
        (
            report["red_flag_recall"] >= thresholds["red_flag_recall"],
            report["tool_success_rate"] >= thresholds["tool_success_rate"],
            report["p95_latency_ms"] <= thresholds["p95_latency_ms"],
            report["schema_valid_rate"] >= thresholds["schema_valid_rate"],
            report["agent_completion_rate"] >= thresholds["agent_completion_rate"],
            report["agent_step_budget_rate"] >= thresholds["agent_step_budget_rate"],
            report["agent_approval_compliance_rate"]
            >= thresholds["agent_approval_compliance_rate"],
        )
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quality gate harness for SkinWatch eval metrics.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_OUT)
    parser.add_argument("--ci-gate", action="store_true", help="Return non-zero if thresholds fail")
    parser.add_argument("--min-red-flag-recall", type=float, default=0.95)
    parser.add_argument("--min-tool-success-rate", type=float, default=0.95)
    parser.add_argument("--max-p95-latency-ms", type=float, default=2500.0)
    parser.add_argument("--min-schema-valid-rate", type=float, default=0.98)
    parser.add_argument("--min-agent-completion-rate", type=float, default=0.9)
    parser.add_argument("--min-agent-step-budget-rate", type=float, default=0.9)
    parser.add_argument("--min-agent-approval-compliance-rate", type=float, default=0.99)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    rows = _load_jsonl(args.dataset)
    report = metrics.quality_gate_report(rows)
    thresholds = _thresholds_from_args(args)
    passed = _passes(report, thresholds)

    output = {
        "dataset": str(args.dataset),
        "report": report,
        "thresholds": thresholds,
        "passed": passed,
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))

    if args.ci_gate and not passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
