from __future__ import annotations

import inspect
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable

from backend.agent.guardrails import safety_checks as guardrails
from backend.agent.rag import retriever as retrieval
from backend.agent.tools import interaction_tools
from backend.agent.tools import routine_tools
from backend.db.repository import automation as automation_service
from backend.db.repository import records_store

ToolRunner = Callable[[dict[str, Any]], Any]


@dataclass(frozen=True)
class AgentTool:
    name: str
    description: str
    input_schema: dict[str, Any]
    runner: ToolRunner
    requires_approval: bool = False

    def run(self, params: dict[str, Any] | None = None) -> Any:
        return self.runner(params or {})


def _run_medical_records_query(params: dict[str, Any]) -> dict[str, Any]:
    resource_type = str(params.get("resource_type") or "").strip()
    if not resource_type:
        raise ValueError("resource_type is required")
    patient_id = params.get("patient_id")
    filters = params.get("filters") or {}
    rows = records_store.query_resources(resource_type, patient_id, filters)
    return {"results": rows}


def _run_guideline_search(params: dict[str, Any]) -> dict[str, Any]:
    query = str(params.get("query") or "").strip()
    if not query:
        raise ValueError("query is required")
    limit = int(params.get("limit") or 3)
    hits = retrieval.search_guidelines(query, limit=limit)
    return {
        "results": [
            {
                "id": hit.id,
                "title": hit.title,
                "source": hit.source,
                "score": hit.score,
                "content": hit.content,
                "condition": hit.condition,
                "severity": hit.severity,
            }
            for hit in hits
        ]
    }


def _run_guardrails_check(params: dict[str, Any]) -> dict[str, Any]:
    symptoms_text = str(params.get("symptoms_text") or "").strip()
    if not symptoms_text:
        raise ValueError("symptoms_text is required")
    patient_id = params.get("patient_id")
    patient_facts: dict[str, Any] = {}
    if patient_id:
        patient_facts = retrieval.fetch_patient_facts(str(patient_id))
    result = guardrails.check(
        symptoms_text=symptoms_text,
        asr_text=params.get("asr_text"),
        patient_facts=patient_facts,
        image_summary=params.get("image_summary") or {},
        entities=params.get("entities") or {},
    )
    return {
        "red_flag": result.red_flag,
        "triage_override": result.triage_override,
        "image_action": result.image_action,
        "hits": [
            {
                "rule_id": hit.rule_id,
                "outcome": hit.outcome,
                "message": hit.message,
                "triage": hit.triage,
            }
            for hit in result.hits
        ],
    }


def _run_careplan_write(params: dict[str, Any]) -> dict[str, Any]:
    patient_id = str(params.get("patient_id") or "").strip()
    if not patient_id:
        raise ValueError("patient_id is required")
    careplan = params.get("careplan")
    if not isinstance(careplan, dict):
        raise ValueError("careplan must be an object")
    careplan_id = routine_tools.write(patient_id, {"careplan": careplan})
    return {"careplan_id": careplan_id}


def _run_automation_log(params: dict[str, Any]) -> dict[str, Any]:
    workflow_name = str(params.get("workflow_name") or "").strip()
    status = str(params.get("status") or "").strip()
    if not workflow_name or not status:
        raise ValueError("workflow_name and status are required")
    run_id = automation_service.log_run(
        workflow_name=workflow_name,
        status=status,
        payload=params.get("payload"),
        error=params.get("error"),
    )
    return {"automation_run_id": run_id}


async def _run_triage_generate(params: dict[str, Any]) -> dict[str, Any]:
    context = params.get("context")
    if not isinstance(context, dict):
        raise ValueError("context is required")
    response = await interaction_tools.generate_triage(context)
    return {"response": response}


def _tool_specs() -> list[AgentTool]:
    return [
        AgentTool(
            name="medical_records.query",
            description="Query typed medical records and canonical JSON resources",
            input_schema={
                "type": "object",
                "properties": {
                    "resource_type": {"type": "string"},
                    "patient_id": {"type": "string"},
                    "filters": {"type": "object"},
                },
                "required": ["resource_type"],
            },
            runner=_run_medical_records_query,
        ),
        AgentTool(
            name="guideline.search",
            description="Retrieve curated guideline snippets for RAG grounding",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 8},
                },
                "required": ["query"],
            },
            runner=_run_guideline_search,
        ),
        AgentTool(
            name="guardrails.check",
            description="Run deterministic safety checks over user inputs",
            input_schema={
                "type": "object",
                "properties": {
                    "symptoms_text": {"type": "string"},
                    "patient_id": {"type": "string"},
                    "asr_text": {"type": "string"},
                    "image_summary": {"type": "object"},
                    "entities": {"type": "object"},
                },
                "required": ["symptoms_text"],
            },
            runner=_run_guardrails_check,
        ),
        AgentTool(
            name="careplan.write",
            description="Persist a care plan payload and return the generated careplan id",
            input_schema={
                "type": "object",
                "properties": {
                    "patient_id": {"type": "string"},
                    "careplan": {"type": "object"},
                },
                "required": ["patient_id", "careplan"],
            },
            runner=_run_careplan_write,
            requires_approval=True,
        ),
        AgentTool(
            name="automations.log",
            description="Record workflow telemetry and status transitions",
            input_schema={
                "type": "object",
                "properties": {
                    "workflow_name": {"type": "string"},
                    "status": {"type": "string"},
                    "payload": {"type": "object"},
                    "error": {"type": "string"},
                },
                "required": ["workflow_name", "status"],
            },
            runner=_run_automation_log,
        ),
        AgentTool(
            name="triage.generate",
            description="Generate a triage response from a prepared context payload",
            input_schema={
                "type": "object",
                "properties": {"context": {"type": "object"}},
                "required": ["context"],
            },
            runner=_run_triage_generate,
        ),
    ]


@lru_cache(maxsize=1)
def get_tool_registry() -> dict[str, AgentTool]:
    return {tool.name: tool for tool in _tool_specs()}


def list_tool_descriptors() -> list[dict[str, Any]]:
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.input_schema,
            "requires_approval": tool.requires_approval,
        }
        for tool in get_tool_registry().values()
    ]


def run_tool(tool_name: str, params: dict[str, Any] | None = None) -> Any:
    tool = get_tool_registry().get(tool_name)
    if not tool:
        raise KeyError(f"Tool '{tool_name}' not found")
    return tool.run(params)


async def arun_tool(tool_name: str, params: dict[str, Any] | None = None) -> Any:
    result = run_tool(tool_name, params)
    if inspect.isawaitable(result):
        return await result
    return result
