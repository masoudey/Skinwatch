import pytest

from backend.mcp.server import permissions


def test_careplan_tool_requires_approval():
    assert permissions.requires_approval("careplan.write") is True


def test_scope_check_allows_device_access_for_guardrails():
    permissions.ensure_tool_scope("guardrails.check", ["device"])


def test_scope_check_rejects_missing_scope():
    with pytest.raises(PermissionError):
        permissions.ensure_tool_scope("careplan.write", ["device"])
