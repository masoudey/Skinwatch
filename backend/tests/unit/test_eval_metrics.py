from backend.eval import metrics


def test_quality_gate_metrics_compute_expected_values():
    rows = [
        {"metric": "red_flag", "expected_red_flag": True, "predicted_red_flag": True},
        {"metric": "red_flag", "expected_red_flag": True, "predicted_red_flag": False},
        {"metric": "tool_call", "status": "ok"},
        {"metric": "tool_call", "status": "error"},
        {"metric": "latency", "latency_ms": 100},
        {"metric": "latency", "latency_ms": 200},
        {"metric": "latency", "latency_ms": 300},
        {"metric": "schema_validation", "valid": True},
        {"metric": "schema_validation", "valid": False},
        {"metric": "agent_run", "completed": True, "within_step_budget": True},
        {"metric": "agent_run", "completed": False, "within_step_budget": False},
        {"metric": "agent_tool_policy", "compliant": True},
        {"metric": "agent_tool_policy", "compliant": False},
    ]
    report = metrics.quality_gate_report(rows)
    assert report["red_flag_recall"] == 0.5
    assert report["tool_success_rate"] == 0.5
    assert report["p95_latency_ms"] == 300
    assert report["schema_valid_rate"] == 0.5
    assert report["agent_completion_rate"] == 0.5
    assert report["agent_step_budget_rate"] == 0.5
    assert report["agent_approval_compliance_rate"] == 0.5
