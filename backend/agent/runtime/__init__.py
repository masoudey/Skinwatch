from __future__ import annotations

from functools import lru_cache

from loguru import logger

from backend.agent.runtime.base import AgentRuntime
from backend.agent.runtime.langgraph_runtime import LangGraphRuntime
from backend.agent.runtime.openai_agents_runtime import OpenAIAgentsRuntime
from backend.api.app.settings import get_settings

SUPPORTED_RUNTIMES = {"langgraph", "openai_agents"}


@lru_cache(maxsize=1)
def get_runtime() -> AgentRuntime:
    runtime_name = (get_settings().agent_runtime or "langgraph").strip().lower()
    if runtime_name == "openai_agents":
        logger.info("Using OpenAI-agents runtime")
        return OpenAIAgentsRuntime()
    if runtime_name != "langgraph":
        logger.warning("Unknown AGENT_RUNTIME '{}'; defaulting to langgraph", runtime_name)
    return LangGraphRuntime()


__all__ = ["AgentRuntime", "SUPPORTED_RUNTIMES", "get_runtime"]
