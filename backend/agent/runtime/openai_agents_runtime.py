from __future__ import annotations

import asyncio
import copy
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from time import perf_counter
from typing import Any
from uuid import uuid4

import httpx
from loguru import logger
from openai import OpenAI

from backend.agent.graph.checkpoints.store import InMemoryCheckpointStore
from backend.agent.graph.edges.routing import route_after_guardrails
from backend.agent.graph.nodes import (
    logging_node,
    memory_node,
    nlu_node,
    planner_node,
    rag_node,
    response_node,
    safety_node,
    tool_exec_node,
)
from backend.agent.graph.state import GraphState
from backend.agent.guardrails import safety_checks as guardrails
from backend.agent.runtime.shared_tools import arun_tool, get_tool_registry, list_tool_descriptors
from backend.api.app.schemas.triage import TriageRequest
from backend.api.app.settings import Settings, get_settings
from backend.mcp.server import permissions
from backend.observability.metrics import (
    record_agent_approval_block,
    record_agent_retry,
    record_agent_run,
    record_agent_step,
    record_tool_call,
)

TRIAGE_REQUIRED_FIELDS = {
    "triage",
    "why",
    "what_to_do_now",
    "watch_out",
    "citations",
    "careplan",
}


@dataclass
class AgentStep:
    step: int
    action_type: str
    status: str
    reason: str | None = None
    tool_name: str | None = None
    params: dict[str, Any] | None = None
    observation: dict[str, Any] | None = None


@lru_cache(maxsize=1)
def _checkpoint_store() -> InMemoryCheckpointStore:
    return InMemoryCheckpointStore()


def _split_csv(raw: str | None) -> list[str]:
    return [part.strip() for part in (raw or "").split(",") if part.strip()]


class OpenAIAgentsRuntime:
    """
    Agentic runtime with planner -> act -> observe -> critic loop.
    Tool execution goes through shared MCP-aware policy checks.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._openai_client: OpenAI | None = None
        self._checkpoints = _checkpoint_store()

    async def run(self, request: TriageRequest) -> dict[str, Any]:
        state: GraphState = {"request": request}
        state.update(await tool_exec_node.extract_media(state))
        state.update(await nlu_node.run_nlu(state))
        state.update(await memory_node.load_memory(state))
        state.update(safety_node.run_guardrails(state))

        route = route_after_guardrails(state)
        if route == "triage":
            state.update(await rag_node.build_context(state))
            state.update(await self._run_agentic_triage(state))
            state.update(response_node.postprocess(state))
        elif route == "non_triage":
            state.update(await planner_node.intent_response(state))
        elif route == "medication_update":
            state.update(await planner_node.medication_update_response(state))
        elif route == "clarify":
            state.update(await planner_node.clarification_response(state))
        else:
            state.update(planner_node.emergency_response(state))

        state.update(await logging_node.persist(state))
        return state.get("response", {})

    async def _run_agentic_triage(self, state: GraphState) -> dict[str, Any]:
        request = state["request"]
        session_id = request.agent_session_id or f"agent_{uuid4().hex[:12]}"
        checkpoint_key = f"agent:{session_id}"

        run_state = self._load_checkpoint(checkpoint_key) if request.agent_session_id else None
        if not isinstance(run_state, dict):
            run_state = {
                "session_id": session_id,
                "next_step": 1,
                "steps": [],
                "tool_results": {},
                "critic_feedback": [],
                "termination": None,
            }
        elif run_state.get("termination") == "responded" and isinstance(
            run_state.get("final_response"), dict
        ):
            return {
                "response": run_state["final_response"],
                "agent_trace": {
                    "session_id": session_id,
                    "termination": run_state.get("termination"),
                    "steps": run_state.get("steps", []),
                },
                "agent_session_id": session_id,
                "skip_careplan_persist": False,
            }

        scopes = self._resolve_scopes(request)
        approved_tools = self._resolve_approved_tools(request)
        max_steps = max(1, int(self._settings.agent_max_steps))
        candidate_response: dict[str, Any] | None = None

        for step_idx in range(int(run_state.get("next_step") or 1), max_steps + 1):
            action = await self._next_action(state, run_state, step_idx, scopes, approved_tools)
            action_type = str(action.get("type") or "").strip().lower()

            if action_type == "respond":
                raw_response = action.get("response")
                candidate = raw_response if isinstance(raw_response, dict) else {}
                review = await self._review_candidate(state, candidate)
                run_state["steps"].append(
                    asdict(
                        AgentStep(
                            step=step_idx,
                            action_type="respond",
                            status="approved" if review["approved"] else "rejected",
                            reason=str(action.get("reason") or ""),
                            observation={"issues": review["issues"]},
                        )
                    )
                )
                record_agent_step("respond", review["approved"])
                if review["approved"]:
                    candidate_response = review["response"]
                    run_state["termination"] = "responded"
                    run_state["next_step"] = step_idx + 1
                    self._save_checkpoint(checkpoint_key, run_state)
                    break
                run_state["critic_feedback"] = review["issues"]
                run_state["next_step"] = step_idx + 1
                self._save_checkpoint(checkpoint_key, run_state)
                continue

            tool_exec = await self._execute_tool_action(
                action=action,
                step_idx=step_idx,
                scopes=scopes,
                approved_tools=approved_tools,
            )
            run_state["steps"].append(tool_exec["step_record"])
            run_state["next_step"] = step_idx + 1
            record_agent_step("tool", tool_exec["ok"])

            if tool_exec["ok"]:
                tool_name = tool_exec["tool_name"]
                result = tool_exec["result"]
                run_state.setdefault("tool_results", {})[tool_name] = result
                self._apply_tool_result(state, tool_name, result)
            self._save_checkpoint(checkpoint_key, run_state)

        within_budget = run_state.get("termination") == "responded"
        if candidate_response is None:
            candidate_response = self._fallback_response(state)
            run_state["termination"] = "max_steps"

        careplan_out = await self._maybe_persist_careplan(
            request=request,
            response=candidate_response,
            scopes=scopes,
            approved_tools=approved_tools,
        )
        final_response = careplan_out["response"]

        run_state["final_response"] = final_response
        run_state["next_step"] = max_steps + 1
        self._save_checkpoint(checkpoint_key, run_state)
        completed = run_state.get("termination") == "responded"
        record_agent_run(completed=completed, within_step_budget=within_budget)

        return {
            "response": final_response,
            "agent_trace": {
                "session_id": session_id,
                "termination": run_state.get("termination"),
                "steps": run_state.get("steps", []),
            },
            "agent_session_id": session_id,
            "skip_careplan_persist": careplan_out["skip_careplan_persist"],
        }

    async def _next_action(
        self,
        state: GraphState,
        run_state: dict[str, Any],
        step_idx: int,
        scopes: list[str],
        approved_tools: set[str],
    ) -> dict[str, Any]:
        if self._settings.agent_enable_llm_planner:
            planned = await self._planner_action(state, run_state, step_idx, scopes, approved_tools)
            if isinstance(planned, dict) and str(planned.get("type") or "").strip().lower() in {
                "tool",
                "respond",
            }:
                return planned
        return self._deterministic_action(state, run_state)

    async def _planner_action(
        self,
        state: GraphState,
        run_state: dict[str, Any],
        step_idx: int,
        scopes: list[str],
        approved_tools: set[str],
    ) -> dict[str, Any] | None:
        context = state.get("context") or {}
        tools: list[dict[str, Any]] = []
        for descriptor in list_tool_descriptors():
            policy = permissions.policy_for_tool(descriptor["name"])
            tools.append(
                {
                    "name": descriptor["name"],
                    "description": descriptor["description"],
                    "requires_approval": bool(descriptor.get("requires_approval"))
                    or policy.require_approval,
                    "allowed_scopes": list(policy.scopes),
                    "input_schema": descriptor.get("input_schema", {}),
                }
            )

        compact_context = {
            "patient_id": state["request"].patient_id,
            "symptoms_text": state["request"].symptoms_text,
            "combined_text": state.get("combined_text"),
            "nlu_intent": state.get("nlu_intent"),
            "nlu_entities": state.get("nlu_entities") or {},
            "guardrail": {
                "red_flag": bool(getattr(state.get("guardrail_result"), "red_flag", False)),
                "triage_override": getattr(state.get("guardrail_result"), "triage_override", None),
            },
            "guidelines": [
                {"title": item.get("title"), "score": item.get("score")}
                for item in (context.get("guidelines") or [])[:4]
            ],
        }
        planner_input = {
            "step": step_idx,
            "max_steps": self._settings.agent_max_steps,
            "scopes": scopes,
            "approved_tools": sorted(approved_tools),
            "critic_feedback": run_state.get("critic_feedback", []),
            "recent_steps": run_state.get("steps", [])[-4:],
            "tool_results": run_state.get("tool_results", {}),
            "context": compact_context,
            "tools": tools,
        }

        messages = [
            {
                "role": "system",
                "content": (
                    "You are an autonomous clinical triage planner. "
                    "At each step return JSON only with either: "
                    "{\"type\":\"tool\",\"tool_name\":\"...\",\"params\":{...},\"reason\":\"...\"} "
                    "or {\"type\":\"respond\",\"response\":{triage schema},\"reason\":\"...\"}. "
                    "Use one tool at a time. Respect scopes and approval constraints. "
                    "If red flags exist, prioritize emergency-safe guidance."
                ),
            },
            {"role": "user", "content": json.dumps(planner_input, ensure_ascii=False)},
        ]
        return await self._llm_json(messages, temperature=0.1, max_tokens=900)

    def _deterministic_action(self, state: GraphState, run_state: dict[str, Any]) -> dict[str, Any]:
        guardrail_result = state.get("guardrail_result")
        if guardrail_result and guardrail_result.red_flag:
            return {
                "type": "respond",
                "reason": "Deterministic emergency route from guardrails",
                "response": guardrail_result.to_emergency_response(),
            }

        tool_results = run_state.get("tool_results") or {}
        triage_generated = tool_results.get("triage.generate")
        if isinstance(triage_generated, dict) and isinstance(triage_generated.get("response"), dict):
            return {
                "type": "respond",
                "reason": "Use generated triage response",
                "response": triage_generated["response"],
            }

        if "guideline.search" not in tool_results:
            query = state.get("combined_text") or state["request"].symptoms_text
            return {
                "type": "tool",
                "tool_name": "guideline.search",
                "params": {"query": query, "limit": 4},
                "reason": "Fetch grounding snippets before response generation",
            }

        context = state.get("context") or {}
        return {
            "type": "tool",
            "tool_name": "triage.generate",
            "params": {"context": context},
            "reason": "Generate structured triage payload",
        }

    async def _execute_tool_action(
        self,
        *,
        action: dict[str, Any],
        step_idx: int,
        scopes: list[str],
        approved_tools: set[str],
    ) -> dict[str, Any]:
        tool_name = str(action.get("tool_name") or "").strip()
        params = action.get("params") if isinstance(action.get("params"), dict) else {}
        reason = str(action.get("reason") or "")

        if not tool_name:
            return {
                "ok": False,
                "tool_name": "",
                "result": {"error": "tool_name is required"},
                "step_record": asdict(
                    AgentStep(
                        step=step_idx,
                        action_type="tool",
                        status="invalid",
                        reason=reason,
                        observation={"error": "tool_name is required"},
                    )
                ),
            }

        auth = self._authorize_tool_call(tool_name, scopes, approved_tools)
        if not auth["ok"]:
            if auth["status"] == "approval_required":
                record_agent_approval_block()
            return {
                "ok": False,
                "tool_name": tool_name,
                "result": {"error": auth["detail"]},
                "step_record": asdict(
                    AgentStep(
                        step=step_idx,
                        action_type="tool",
                        status=auth["status"],
                        reason=reason,
                        tool_name=tool_name,
                        params=params,
                        observation={"error": auth["detail"]},
                    )
                ),
            }

        run_result = await self._run_tool_with_retries(tool_name, params)
        status = "success" if run_result["ok"] else "error"
        step_record = asdict(
            AgentStep(
                step=step_idx,
                action_type="tool",
                status=status,
                reason=reason,
                tool_name=tool_name,
                params=params,
                observation={
                    "latency_ms": run_result["latency_ms"],
                    "attempts": run_result["attempts"],
                    "error": run_result.get("error"),
                },
            )
        )
        record_tool_call(run_result["ok"])
        return {
            "ok": run_result["ok"],
            "tool_name": tool_name,
            "result": run_result.get("result") if run_result["ok"] else {"error": run_result.get("error")},
            "step_record": step_record,
        }

    def _authorize_tool_call(
        self,
        tool_name: str,
        scopes: list[str],
        approved_tools: set[str],
    ) -> dict[str, Any]:
        registry = get_tool_registry()
        tool = registry.get(tool_name)
        if not tool:
            return {"ok": False, "status": "not_found", "detail": f"Tool '{tool_name}' not found"}

        try:
            permissions.ensure_tool_scope(tool_name, scopes)
        except PermissionError as exc:
            return {"ok": False, "status": "scope_denied", "detail": str(exc)}

        needs_approval = permissions.requires_approval(tool_name) or bool(tool.requires_approval)
        if needs_approval and not self._is_tool_approved(tool_name, approved_tools):
            return {
                "ok": False,
                "status": "approval_required",
                "detail": (
                    f"Tool '{tool_name}' requires approval. "
                    "Add it to request.agent_approved_tools or send approval header."
                ),
            }

        return {"ok": True, "status": "ok", "detail": ""}

    async def _run_tool_with_retries(self, tool_name: str, params: dict[str, Any]) -> dict[str, Any]:
        attempts = max(1, int(self._settings.agent_max_tool_retries) + 1)
        backoff_ms = max(0, int(self._settings.agent_retry_backoff_ms))
        for idx in range(attempts):
            started = perf_counter()
            try:
                result = await arun_tool(tool_name, params)
                return {
                    "ok": True,
                    "result": result,
                    "attempts": idx + 1,
                    "latency_ms": round((perf_counter() - started) * 1000, 2),
                }
            except Exception as exc:  # pragma: no cover - depends on tool/runtime services
                logger.warning(
                    "Tool call failed (tool={}, attempt={}/{}): {}",
                    tool_name,
                    idx + 1,
                    attempts,
                    exc,
                )
                if idx + 1 >= attempts:
                    return {
                        "ok": False,
                        "error": str(exc),
                        "attempts": idx + 1,
                        "latency_ms": round((perf_counter() - started) * 1000, 2),
                    }
                record_agent_retry()
                await asyncio.sleep((backoff_ms / 1000) * (2**idx))

        return {"ok": False, "error": "retry loop exhausted", "attempts": attempts, "latency_ms": 0.0}

    def _apply_tool_result(self, state: GraphState, tool_name: str, result: dict[str, Any] | Any) -> None:
        context = state.setdefault("context", {}) if isinstance(state.get("context"), dict) else {}
        if tool_name == "guideline.search" and isinstance(result, dict):
            context["guidelines"] = result.get("results") or []
            state["context"] = context

    async def _review_candidate(
        self,
        state: GraphState,
        candidate: dict[str, Any],
    ) -> dict[str, Any]:
        response = guardrails.normalize_response(copy.deepcopy(candidate))
        issues: list[str] = []

        guardrail_result = state.get("guardrail_result")
        if guardrail_result and guardrail_result.red_flag and response.get("triage") != "EMERGENCY":
            issues.append("Red flag present; triage escalated to EMERGENCY.")
            response["triage"] = "EMERGENCY"
            response.setdefault("why", []).append("Safety escalation due to red-flag findings.")

        if self._settings.agent_enable_llm_critic:
            llm_review = await self._critic_review(state, response)
            if isinstance(llm_review, dict):
                llm_issues = llm_review.get("issues")
                if isinstance(llm_issues, list):
                    issues.extend(str(item) for item in llm_issues)
                revised = llm_review.get("revised_response")
                if isinstance(revised, dict):
                    response = guardrails.normalize_response(revised)
                approved = llm_review.get("approved")
                if approved is False and not isinstance(revised, dict):
                    return {"approved": False, "issues": issues or ["Critic requested revision."], "response": response}

        missing = TRIAGE_REQUIRED_FIELDS.difference(response.keys())
        if missing:
            issues.append(f"Missing required response fields: {', '.join(sorted(missing))}")
            return {"approved": False, "issues": issues, "response": response}

        response = guardrails.post_validate(response, state.get("patient_facts") or {})
        return {"approved": True, "issues": issues, "response": response}

    async def _critic_review(self, state: GraphState, candidate: dict[str, Any]) -> dict[str, Any] | None:
        critic_input = {
            "candidate": candidate,
            "guardrail": {
                "red_flag": bool(getattr(state.get("guardrail_result"), "red_flag", False)),
                "triage_override": getattr(state.get("guardrail_result"), "triage_override", None),
            },
            "required_fields": sorted(TRIAGE_REQUIRED_FIELDS),
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a strict clinical safety critic. Return JSON only with: "
                    "{\"approved\":true|false,\"issues\":[...],\"revised_response\":{... optional ...}}. "
                    "Approve only if response is safe, schema-valid, and coherent."
                ),
            },
            {"role": "user", "content": json.dumps(critic_input, ensure_ascii=False)},
        ]
        return await self._llm_json(messages, temperature=0.0, max_tokens=800)

    async def _maybe_persist_careplan(
        self,
        *,
        request: TriageRequest,
        response: dict[str, Any],
        scopes: list[str],
        approved_tools: set[str],
    ) -> dict[str, Any]:
        if not isinstance(response.get("careplan"), dict):
            return {"response": response, "skip_careplan_persist": False}
        if response.get("careplan_id"):
            return {"response": response, "skip_careplan_persist": False}

        auth = self._authorize_tool_call("careplan.write", scopes, approved_tools)
        if not auth["ok"]:
            if auth["status"] == "approval_required":
                record_agent_approval_block()
            response.setdefault("watch_out", []).append(
                "Care plan persistence requires explicit approval and was skipped for this run."
            )
            return {"response": response, "skip_careplan_persist": True}

        result = await self._run_tool_with_retries(
            "careplan.write",
            {"patient_id": request.patient_id, "careplan": response.get("careplan") or {}},
        )
        record_tool_call(result["ok"])
        if result["ok"] and isinstance(result.get("result"), dict):
            careplan_id = result["result"].get("careplan_id")
            if careplan_id:
                response["careplan_id"] = careplan_id
                return {"response": response, "skip_careplan_persist": False}

        response.setdefault("watch_out", []).append("Care plan storage failed; retry in a follow-up request.")
        return {"response": response, "skip_careplan_persist": True}

    async def _llm_json(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any] | None:
        payload = {
            "model": self._settings.llm_model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }

        if self._settings.openai_api_key:
            try:
                response = await asyncio.to_thread(self._chat_completion_openai, payload)
                parsed = self._parse_json_like(response)
                if isinstance(parsed, dict):
                    return parsed
            except Exception as exc:  # pragma: no cover - external API dependency
                logger.warning("Planner OpenAI call failed: {}", exc)

        timeout_seconds = max(1.0, float(self._settings.agent_llm_timeout_seconds))
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            try:
                response = await client.post(self._settings.llm_url, json=payload)
                response.raise_for_status()
                parsed = self._parse_json_like(response.json())
                if isinstance(parsed, dict):
                    return parsed
            except Exception as exc:  # pragma: no cover - network-dependent
                logger.warning("Planner HTTP fallback failed: {}", exc)
        return None

    def _chat_completion_openai(self, payload: dict[str, Any]) -> Any:
        client = self._get_openai_client()
        response = client.chat.completions.create(**payload)
        return response.choices[0].message.content

    def _get_openai_client(self) -> OpenAI:
        if self._openai_client is None:
            self._openai_client = OpenAI(
                api_key=self._settings.openai_api_key or "none",
                base_url=self._settings.openai_base_url or self._settings.llm_url,
            )
        return self._openai_client

    def _parse_json_like(self, raw: Any) -> dict[str, Any] | None:
        if isinstance(raw, dict):
            if "choices" in raw and isinstance(raw.get("choices"), list) and raw["choices"]:
                content = raw["choices"][0].get("message", {}).get("content")
                return self._parse_json_like(content)
            return raw
        if isinstance(raw, str):
            text = raw.strip()
            text = text.replace("```json", "").replace("```", "").strip()
            first = text.find("{")
            last = text.rfind("}")
            if first != -1 and last != -1 and last > first:
                text = text[first : last + 1]
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                return None
            return parsed if isinstance(parsed, dict) else None
        return None

    def _fallback_response(self, state: GraphState) -> dict[str, Any]:
        guardrail_result = state.get("guardrail_result")
        if guardrail_result and guardrail_result.red_flag:
            return guardrail_result.to_emergency_response()
        return {
            "triage": "HOME_CARE",
            "why": ["Agent reached step budget; returning conservative fallback guidance."],
            "what_to_do_now": [
                "Monitor symptoms closely and share more details or media in a follow-up request."
            ],
            "watch_out": ["Seek urgent care immediately if severe or rapidly worsening symptoms appear."],
            "citations": ["system:agent_fallback"],
            "careplan": {"status": "draft", "summary": "Fallback due to agent step budget."},
        }

    def _resolve_scopes(self, request: TriageRequest) -> list[str]:
        if request.agent_scopes:
            normalized = [scope.strip().lower() for scope in request.agent_scopes if scope]
            return sorted(set(item for item in normalized if item))
        defaults = [scope.strip().lower() for scope in _split_csv(self._settings.agent_default_scopes)]
        defaults = [scope for scope in defaults if scope]
        return defaults or ["api"]

    def _resolve_approved_tools(self, request: TriageRequest) -> set[str]:
        approved = set(_split_csv(self._settings.agent_auto_approved_tools))
        approved.update(tool.strip() for tool in request.agent_approved_tools if tool and tool.strip())
        return approved

    @staticmethod
    def _is_tool_approved(tool_name: str, approved_tools: set[str]) -> bool:
        normalized = {item.strip() for item in approved_tools if item and item.strip()}
        return "*" in normalized or tool_name in normalized

    def _load_checkpoint(self, key: str) -> dict[str, Any] | None:
        if not self._settings.agent_checkpointing:
            return None
        checkpoint = self._checkpoints.load(key)
        if not isinstance(checkpoint, dict):
            return None
        return copy.deepcopy(checkpoint)

    def _save_checkpoint(self, key: str, payload: dict[str, Any]) -> None:
        if not self._settings.agent_checkpointing:
            return
        self._checkpoints.save(key, copy.deepcopy(payload))
