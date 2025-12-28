from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from backend.agent.tools import routine_tools as careplan
from backend.db.repository import knowledge as fhir_store
from backend.agent.guardrails import safety_checks as guardrails
from backend.agent.rag import retriever as retrieval
from backend.db.repository import automation as automation_service


ToolExecutor = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass
class ToolDefinition:
    name: str
    description: str
    input_schema: dict[str, Any]
    executor: ToolExecutor


class MCPToolkit:
    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._register_default_tools()

    def _register(self, definition: ToolDefinition) -> None:
        self._tools[definition.name] = definition

    def _register_default_tools(self) -> None:
        self._register(
            ToolDefinition(
                name="fhir.query",
                description="Query FHIR resources stored in Postgres",
                input_schema={
                    "type": "object",
                    "properties": {
                        "resource_type": {"type": "string"},
                        "patient_id": {"type": "string"},
                        "filters": {"type": "object"},
                    },
                    "required": ["resource_type"],
                },
                executor=self._run_fhir_query,
            )
        )
        self._register(
            ToolDefinition(
                name="guideline.search",
                description="Retrieve curated medical guideline snippets via pgvector",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 5},
                    },
                    "required": ["query"],
                },
                executor=self._run_guideline_search,
            )
        )
        self._register(
            ToolDefinition(
                name="guardrails.check",
                description="Run deterministic safety checks (red flags, contraindications, image quality)",
                input_schema={
                    "type": "object",
                    "properties": {
                        "symptoms_text": {"type": "string"},
                        "patient_id": {"type": "string"},
                        "asr_text": {"type": "string"},
                        "image_summary": {"type": "object"},
                    },
                    "required": ["symptoms_text"],
                },
                executor=self._run_guardrails_check,
            )
        )
        self._register(
            ToolDefinition(
                name="careplan.write",
                description="Persist a care plan JSON blob for a patient and return the careplan_id",
                input_schema={
                    "type": "object",
                    "properties": {
                        "patient_id": {"type": "string"},
                        "careplan": {"type": "object"},
                    },
                    "required": ["patient_id", "careplan"],
                },
                executor=self._run_careplan_write,
            )
        )
        self._register(
            ToolDefinition(
                name="automations.log",
                description="Append operational telemetry to the automation_runs table",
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
                executor=self._run_automation_log,
            )
        )

    # Tool executors
    def _run_fhir_query(self, params: dict[str, Any]) -> dict[str, Any]:
        resource_type: str = params["resource_type"]
        patient_id: str | None = params.get("patient_id")
        filters: dict[str, Any] | None = params.get("filters")
        rows = fhir_store.query_resources(resource_type, patient_id, filters)
        return {"results": rows}

    def _run_guideline_search(self, params: dict[str, Any]) -> dict[str, Any]:
        query = params["query"]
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
                }
                for hit in hits
            ]
        }

    def _run_guardrails_check(self, params: dict[str, Any]) -> dict[str, Any]:
        patient_id: str | None = params.get("patient_id")
        patient_facts: dict[str, Any] = {}
        if patient_id:
            patient_facts = retrieval.fetch_patient_facts(patient_id)
        result = guardrails.check(
            symptoms_text=params["symptoms_text"],
            asr_text=params.get("asr_text"),
            patient_facts=patient_facts,
            image_summary=params.get("image_summary") or {},
        )
        return {
            "red_flag": result.red_flag,
            "triage_override": result.triage_override,
            "image_action": result.image_action,
            "hits": [hit.__dict__ for hit in result.hits],
        }

    def _run_careplan_write(self, params: dict[str, Any]) -> dict[str, Any]:
        patient_id = params["patient_id"]
        response = {"careplan": params["careplan"]}
        careplan_id = careplan.write(patient_id, response)
        return {"careplan_id": careplan_id}

    def _run_automation_log(self, params: dict[str, Any]) -> dict[str, Any]:
        run_id = automation_service.log_run(
            workflow_name=params["workflow_name"],
            status=params["status"],
            payload=params.get("payload"),
            error=params.get("error"),
        )
        return {"automation_run_id": run_id}

    # Public API
    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": definition.name,
                "description": definition.description,
                "input_schema": definition.input_schema,
            }
            for definition in self._tools.values()
        ]

    def run_tool(self, tool_name: str, params: dict[str, Any]) -> dict[str, Any]:
        if tool_name not in self._tools:
            raise KeyError(f"Tool '{tool_name}' not found")
        return self._tools[tool_name].executor(params)


toolkit = MCPToolkit()
