from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, StateGraph

from backend.agent.graph.edges.routing import route_after_guardrails
from backend.agent.graph.nodes import logging_node, memory_node, nlu_node, planner_node, rag_node, response_node, safety_node, tool_exec_node
from backend.agent.graph.state import GraphState


@lru_cache(maxsize=1)
def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("extract_media", tool_exec_node.extract_media)
    graph.add_node("nlu", nlu_node.run_nlu)
    graph.add_node("memory", memory_node.load_memory)
    graph.add_node("guardrails", safety_node.run_guardrails)
    graph.add_node("intent_response", planner_node.intent_response)
    graph.add_node("medication_update", planner_node.medication_update_response)
    graph.add_node("clarify_response", planner_node.clarification_response)
    graph.add_node("emergency_response", planner_node.emergency_response)
    graph.add_node("build_context", rag_node.build_context)
    graph.add_node("generate", tool_exec_node.generate_response)
    graph.add_node("postprocess", response_node.postprocess)
    graph.add_node("persist", logging_node.persist)

    graph.set_entry_point("extract_media")
    graph.add_edge("extract_media", "nlu")
    graph.add_edge("nlu", "memory")
    graph.add_edge("memory", "guardrails")
    graph.add_conditional_edges(
        "guardrails",
        route_after_guardrails,
        {
            "non_triage": "intent_response",
            "medication_update": "medication_update",
            "clarify": "clarify_response",
            "red_flag": "emergency_response",
            "triage": "build_context",
        },
    )
    graph.add_edge("intent_response", "persist")
    graph.add_edge("medication_update", "persist")
    graph.add_edge("clarify_response", "persist")
    graph.add_edge("emergency_response", "persist")
    graph.add_edge("build_context", "generate")
    graph.add_edge("generate", "postprocess")
    graph.add_edge("postprocess", "persist")
    graph.add_edge("persist", END)
    return graph.compile()
