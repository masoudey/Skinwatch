from __future__ import annotations

import pytest

from backend.agent.runtime.openai_agents_runtime import OpenAIAgentsRuntime
from backend.api.app.schemas.triage import TriageRequest
from backend.api.app.settings import get_settings


@pytest.fixture
def runtime() -> OpenAIAgentsRuntime:
    settings = get_settings().model_copy(deep=True)
    settings.agent_enable_llm_planner = False
    settings.agent_enable_llm_critic = False
    settings.agent_checkpointing = False
    settings.agent_max_tool_retries = 2
    return OpenAIAgentsRuntime(settings=settings)


def _request() -> TriageRequest:
    return TriageRequest(patient_id="p1", symptoms_text="itchy rash")


def test_authorize_tool_requires_approval(runtime: OpenAIAgentsRuntime):
    auth = runtime._authorize_tool_call("careplan.write", ["api"], approved_tools=set())
    assert auth["ok"] is False
    assert auth["status"] == "approval_required"


def test_deterministic_action_progression(runtime: OpenAIAgentsRuntime):
    state = {"request": _request(), "context": {}}
    first = runtime._deterministic_action(state, {"tool_results": {}})
    assert first["type"] == "tool"
    assert first["tool_name"] == "guideline.search"

    second = runtime._deterministic_action(state, {"tool_results": {"guideline.search": {"results": []}}})
    assert second["type"] == "tool"
    assert second["tool_name"] == "triage.generate"

    third = runtime._deterministic_action(
        state,
        {"tool_results": {"triage.generate": {"response": {"triage": "HOME_CARE"}}}},
    )
    assert third["type"] == "respond"


@pytest.mark.asyncio
async def test_maybe_persist_careplan_skips_without_approval(runtime: OpenAIAgentsRuntime):
    response = {
        "triage": "HOME_CARE",
        "why": ["ok"],
        "what_to_do_now": ["rest"],
        "watch_out": [],
        "citations": ["c1"],
        "careplan": {"status": "draft"},
    }

    out = await runtime._maybe_persist_careplan(
        request=_request(),
        response=response,
        scopes=["api"],
        approved_tools={"triage.generate"},
    )

    assert out["skip_careplan_persist"] is True
    assert "requires explicit approval" in " ".join(out["response"]["watch_out"])


@pytest.mark.asyncio
async def test_tool_retry_succeeds_on_second_attempt(
    runtime: OpenAIAgentsRuntime,
    monkeypatch: pytest.MonkeyPatch,
):
    calls = {"count": 0}

    async def flaky_tool(tool_name: str, params: dict):
        assert tool_name == "guideline.search"
        _ = params
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("temporary failure")
        return {"results": [{"title": "ok"}]}

    monkeypatch.setattr("backend.agent.runtime.openai_agents_runtime.arun_tool", flaky_tool)

    result = await runtime._run_tool_with_retries("guideline.search", {"query": "rash"})
    assert result["ok"] is True
    assert result["attempts"] == 2
