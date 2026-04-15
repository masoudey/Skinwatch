from backend.agent.runtime import get_runtime
from backend.agent.runtime.langgraph_runtime import LangGraphRuntime
from backend.agent.runtime.openai_agents_runtime import OpenAIAgentsRuntime
from backend.api.app.settings import get_settings


def test_runtime_defaults_to_langgraph():
    settings = get_settings()
    settings.agent_runtime = "langgraph"
    get_runtime.cache_clear()
    runtime = get_runtime()
    assert isinstance(runtime, LangGraphRuntime)


def test_runtime_switches_to_openai_agents():
    settings = get_settings()
    settings.agent_runtime = "openai_agents"
    get_runtime.cache_clear()
    runtime = get_runtime()
    assert isinstance(runtime, OpenAIAgentsRuntime)
