import asyncio
import contextlib
import json
import logging
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, Literal

from langchain.agents.middleware import AgentMiddleware, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field, ValidationError, create_model

from ric_tools.registry import (
    ARG_MODELS,
    CONTEXT_BOUND_ARGS,
    PROTECTED_TOOLS,
    REASONING_FIELDS,
    RESOURCE_OF,
)
from src.core.llm import message_text
from src.core.settings import setting
from src.observability.logging import log_context
from src.observability.timing import EXECUTION, GOVERNANCE, KNOWLEDGE, TOOL_CALL, span
from src.schema.mongo_run_document import ActionEntry, AgentMessage, KnowledgeEntry
from src.schema.near_rt_ric import (
    GovernanceResult,
    RANActionProposal,
    RANToolResult,
)

logger = logging.getLogger(__name__)

# Invocation-level limits (checked before governance, fail closed):
# a bounded number of protected calls per invocation (stops retry loops),
# at most ONE executed call per tool per invocation (no duplicate or
# conflicting policies for the same record), and no resubmission of the same
# parameters after an LLM review rejection.
# A run may set its own cap (RunSettings.max_protected_calls), read per call.
MAX_PROTECTED_CALLS = int(os.getenv("MAX_PROTECTED_CALLS_PER_INVOCATION", "20"))
# Actions executed per invocation (RunSettings.max_executed_per_invocation): an
# action's effect shows only on the next record, so after the limit the agent
# stops and reports instead of stacking changes it cannot evaluate.
MAX_EXECUTED = int(os.getenv("MAX_EXECUTED_PER_INVOCATION", "4"))
# Total tool calls per invocation (RunSettings.max_tool_calls): reads (what-if
# simulate, knowledge) and executed actions share this budget. The agent calls
# tools one at a time, sees each result, then decides the next; when the budget
# is spent the loop ends.
MAX_TOOL_CALLS = int(os.getenv("MAX_TOOL_CALLS_PER_INVOCATION", "4"))


def _ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f} ms"


def _ms_since(t0: int) -> float:
    return round((time.perf_counter_ns() - t0) / 1e6, 3)

# The RIC agents choose and call the action tools themselves. Each tool in
# PROTECTED_TOOLS (ric_tools/registry.py) is protected: the call is turned into a
# RANActionProposal, validated by the Trust & Governance Agent here, and
# only then executed. RESOURCE_OF gives the network resource each tool
# controls: at most one call per resource is executed per invocation.

# Set on the AIMessage of a tool call the middleware produced itself.
FORCED_FLAG = "forced_by_middleware"


class AuditSink:
    """Per-invocation audit collector.

    `entries` keeps the full entries (proposal, governance, execution) in
    memory for the RIC agent's typed result. Each call is also turned into a
    compact ActionEntry (no invocation context, no duplicated parameters) and
    handed to `on_action`, which the RIC agent wires to the results store, so
    the trail is written as the calls happen. Knowledge lookups are kept the
    same way (`on_knowledge`), so the evidence an agent cites can be checked.
    """

    def __init__(
        self,
        on_action: Callable[[ActionEntry], None] | None = None,
        on_knowledge: Callable[[KnowledgeEntry], None] | None = None,
    ) -> None:
        self.entries: list[dict[str, Any]] = []
        self.actions: list[ActionEntry] = []
        # Protected calls of one invocation are gated one at a time, so the
        # limits see the outcome of the previous call even when the model
        # made several calls in one turn.
        self.lock = asyncio.Lock()
        self.knowledge: list[KnowledgeEntry] = []
        self._on_action = on_action
        self._on_knowledge = on_knowledge

    @staticmethod
    def _emit(callback: Callable[[Any], None] | None, item: Any, tool_call_id: str) -> None:
        if callback is None:
            return
        try:
            callback(item)
        except Exception:
            # The results store must never decide whether an action runs.
            logger.exception("Could not persist audit item %s", tool_call_id)

    def executed(self) -> int:
        """Calls of this invocation that were executed on the RAN."""
        return sum((e.get("execution") or {}).get("status") == "executed" for e in self.entries)

    def total_calls(self) -> int:
        """Every tool call of this invocation: protected actions (executed or
        rejected) plus read tools (what-if simulate, knowledge). They share the
        max_tool_calls budget."""
        return len(self.entries) + len(self.knowledge)

    def add_knowledge(
        self, tool_call_id: str, tool: str, args: dict[str, Any], result: Any,
        ms: float | None = None,
    ) -> None:
        entry = KnowledgeEntry(
            tool_call_id=tool_call_id,
            at=datetime.now(UTC),
            tool=tool,
            args=args,
            result=str(result),
            ms=ms,
        )
        self.knowledge.append(entry)
        self._emit(self._on_knowledge, entry, tool_call_id)

    def __len__(self) -> int:
        return len(self.entries)

    def add(
        self,
        tool_call_id: str,
        submitted: dict[str, Any],
        proposal: RANActionProposal | None,
        decision: GovernanceResult,
        execution: RANToolResult,
        agent_message: AgentMessage | None = None,
        timing: dict[str, float | None] | None = None,
    ) -> None:
        self.entries.append(
            {
                "tool_call_id": tool_call_id,
                "proposal": (proposal.model_dump(mode="json") if proposal is not None else None),
                "governance": decision.model_dump(mode="json"),
                "execution": execution.model_dump(mode="json"),
            }
        )
        action = ActionEntry(
            i=len(self.actions),
            tool_call_id=tool_call_id,
            at=datetime.now(UTC),
            tool=execution.tool_name,
            target=execution.target,
            params={k: v for k, v in execution.parameters.items() if k != "target"},
            reasoning={k: submitted[k] for k in REASONING_FIELDS if k in submitted} or None,
            agent_message=agent_message,
            governance=decision.model_dump(mode="json"),
            execution={
                "status": execution.status,
                "result": execution.result,
                "message": execution.message,
            },
            timing=timing,
        )
        self.actions.append(action)
        self._emit(self._on_action, action, tool_call_id)


# The RIC agent sets this to a fresh AuditSink before calling the LangChain
# agent and reads the same sink afterwards. This avoids depending on in-place
# mutation of the agent state, which LangChain does not guarantee to persist.
RAN_AUDIT: ContextVar[AuditSink | None] = ContextVar("ran_audit", default=None)


def build_submission(tool_name, args):
    remaining = dict(args or {})
    target = remaining.pop("target", None)
    reasoning = {
        key: remaining.pop(key)
        for key in REASONING_FIELDS
        if key in remaining and remaining[key] is not None
    }
    for key in REASONING_FIELDS:
        remaining.pop(key, None)

    submitted = {
        "tool_name": tool_name,
        "target": target,
        "parameters": remaining,
        **reasoning,
    }
    return submitted, {**remaining, "target": target}


def bind_context_args(request):
    """The request with the CONTEXT_BOUND_ARGS its tool declares set from the
    invocation context, whatever the model sent. Without a context value the
    arguments are left alone and governance rejects the call. The model's own
    message is not modified."""
    tool_call = request.tool_call
    model = ARG_MODELS.get(tool_call["name"])
    if model is None:
        return request
    context = ((request.state or {}).get("agent_invocation") or {}).get("context") or {}
    args = dict(tool_call.get("args") or {})
    bound = {
        name: context[name]
        for name in CONTEXT_BOUND_ARGS
        if name in model.model_fields and context.get(name)
    }
    for name, value in bound.items():
        if name in args and args[name] != value:
            logger.warning(
                "%s: the model sent %s=%r; replaced by the invocation's %r.",
                tool_call["name"], name, args[name], value,
            )
    if all(args.get(name) == value for name, value in bound.items()):
        return request
    return request.override(tool_call={**tool_call, "args": {**args, **bound}})


class RANAuthorizationMiddleware(AgentMiddleware):
    """Authorize and audit protected RAN actions before execution.

    An agent may call several protected tools in one invocation. Each call
    is reviewed on its own and gets its own audit entry.
    """

    def __init__(
        self,
        trust_governance_agent,
        protected_tools: frozenset[str] | set[str] = PROTECTED_TOOLS,
    ):
        self.trust_governance_agent = trust_governance_agent
        self.protected_tools = frozenset(protected_tools)

    @staticmethod
    def _tool_result(
        tool_name: str,
        arguments: dict[str, Any],
        status: str,
        result: Any = None,
        message: str | None = None,
    ) -> RANToolResult:
        target = arguments.get("target")

        if status not in {"executed", "rejected", "error"}:
            status = "error"

        if isinstance(result, dict):
            result_data = result
        elif result is None:
            result_data = {}
        else:
            result_data = {"content": str(result)}

        return RANToolResult(
            tool_name=tool_name,
            status=status,
            target=target,
            parameters=arguments,
            result=result_data,
            message=message,
        )

    @staticmethod
    def _calling_message(request, tool_call_id: str) -> AgentMessage | None:
        """The model turn that emitted this tool call: its visible text and
        whether the middleware forced it."""
        for message in reversed((request.state or {}).get("messages") or []):
            if not isinstance(message, AIMessage):
                continue
            if any(call.get("id") == tool_call_id for call in message.tool_calls or []):
                return AgentMessage(
                    text=message_text(message),
                    forced=bool((message.additional_kwargs or {}).get(FORCED_FLAG)),
                )
        return None

    async def awrap_tool_call(
        self,
        request,
        handler: Callable[..., Awaitable[Any]],
    ):
        tool_call = request.tool_call
        # The tool the agent actually chose (kept for the audit record).
        tool_name = tool_call["name"]

        # Read-only tools do not need action authorization; their results are
        # kept so the evidence the agent cites can be checked. They still draw
        # on the shared tool-call budget: once it is spent, the read is refused.
        if tool_name not in self.protected_tools:
            audit = RAN_AUDIT.get()
            max_calls = setting("max_tool_calls", MAX_TOOL_CALLS)
            if audit is not None and audit.total_calls() >= max_calls:
                return ToolMessage(
                    content=(f"[invocation_limit] the tool-call budget of {max_calls} per "
                             "invocation is spent; stop and report."),
                    tool_call_id=tool_call.get("id", ""),
                )
            t0 = time.perf_counter_ns()
            with span(KNOWLEDGE, tool_name, agent=self._agent(request)):
                response = await handler(request)
            if audit is not None:
                content = response.content if isinstance(response, ToolMessage) else response
                audit.add_knowledge(
                    tool_call.get("id", ""), tool_name, tool_call.get("args") or {}, content,
                    ms=_ms_since(t0),
                )
            return response

        # One traced span per protected call, whatever its outcome: a rejected
        # tool never runs, so it would otherwise leave no trace of its own.
        async def gate(_tool_call: dict[str, Any]) -> Any:
            audit = RAN_AUDIT.get()
            async with audit.lock if audit is not None else contextlib.nullcontext():
                with span(TOOL_CALL, tool_name, agent=self._agent(request)) as attrs, \
                        log_context(tool=tool_name):
                    response = await self._gate(request, handler, attrs)
            return response

        return await RunnableLambda(gate).ainvoke(
            tool_call,
            config={"run_name": f"governance {tool_name}", "tags": ["governance"]},
        )

    @staticmethod
    def _agent(request) -> str | None:
        return ((request.state or {}).get("agent_invocation") or {}).get("agent")

    async def _gate(
        self,
        request,
        handler: Callable[..., Awaitable[Any]],
        span_attrs: dict[str, Any] | None = None,
    ):
        """Authorize one protected tool call and execute it only if approved.

        `span_attrs` (the tool_call span's attributes) receives the outcome;
        each audit entry gets the call's timing: total, governance (with its
        LLM review) and execution on the RAN, in ms.
        """
        t_call = time.perf_counter_ns()
        timing: dict[str, float | None] = {"governance_ms": None, "execution_ms": None}
        outcome = span_attrs if span_attrs is not None else {}

        def timed() -> dict[str, float | None]:
            return {"total_ms": _ms_since(t_call), **timing}

        # Before anything reads the arguments: limits, audit, governance and
        # the tool all see the same bound values.
        request = bind_context_args(request)
        tool_call = request.tool_call
        tool_name = tool_call["name"]
        tool_call_id = tool_call["id"]
        # Every argument the model sent is submitted: one the tool does not
        # declare is rejected by governance (schema stage), never dropped.
        submitted, arguments = build_submission(tool_name, tool_call.get("args") or {})
        agent_message = self._calling_message(request, tool_call_id)

        # Fail closed: without an audit collector the action could not be
        # traced, so it is not executed.
        audit = RAN_AUDIT.get()
        if audit is None:
            return ToolMessage(
                content=json.dumps(
                    {
                        "status": "error",
                        "tool_name": tool_name,
                        "message": ("Audit collector not configured; protected action blocked."),
                    }
                ),
                tool_call_id=tool_call_id,
            )

        state = request.state
        invocation = state.get("agent_invocation") or {}

        limit_reason = None
        max_calls = setting("max_protected_calls", MAX_PROTECTED_CALLS)
        max_executed = setting("max_executed_per_invocation", MAX_EXECUTED)
        max_tools = setting("max_tool_calls", MAX_TOOL_CALLS)
        if audit.total_calls() >= max_tools:
            limit_reason = (
                f"[invocation_limit] the tool-call budget of {max_tools} per invocation "
                "(reads and actions together) is spent; stop and report."
            )
        elif len(audit) >= max_calls:
            limit_reason = (
                f"[invocation_limit] at most {max_calls} protected calls "
                "per invocation; stop and report."
            )
        elif audit.executed() >= max_executed:
            limit_reason = (
                f"[invocation_limit] {audit.executed()} action(s) already executed in this "
                f"invocation (at most {max_executed}). Their effect shows on the next record "
                "of this slice; stop and report."
            )
        elif any(
            RESOURCE_OF.get((entry.get("execution") or {}).get("tool_name"))
            == RESOURCE_OF.get(tool_name, tool_name)
            and (entry.get("execution") or {}).get("status") == "executed"
            for entry in audit.entries
        ):
            limit_reason = (
                f"[invocation_limit] the {RESOURCE_OF.get(tool_name, tool_name)} of this "
                "slice was already changed in this invocation; a second (duplicate or "
                "conflicting) change is not allowed."
            )
        elif any(
            (entry.get("governance") or {}).get("failed_stage") == "llm_review"
            and (entry.get("proposal") or {}).get("tool_name") == tool_name
            and (entry.get("proposal") or {}).get("parameters") == submitted["parameters"]
            for entry in audit.entries
        ):
            # The review judges the reasoning: rewording it must not be enough
            # to get the same action through.
            limit_reason = (
                f"[invocation_limit] {tool_name} with these parameters was already "
                "rejected by the review in this invocation; rewording the rationale "
                "does not change the action. Change the parameters or use another tool."
            )
        if limit_reason is not None:
            decision = GovernanceResult(
                approved=False, reason=limit_reason, failed_stage="invocation_limit"
            )
            execution = self._tool_result(tool_name, arguments, "rejected", message=limit_reason)
            self._record(audit, outcome, timed(), tool_call_id, submitted, None, decision,
                         execution, agent_message)
            return ToolMessage(
                content=json.dumps(
                    {"status": "rejected", "tool_name": tool_name, "reason": limit_reason}
                ),
                tool_call_id=tool_call_id,
            )

        # A malformed proposal never reaches governance or the tool. It is
        # still written to the audit (so the reason is visible in Mongo and
        # the invocation is not reported as a bare "error"), and the RIC
        # agent is told what to fix so it can call the tool again.
        try:
            submitted_proposal = RANActionProposal.model_validate(submitted)
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
            )
            reason = f"[invalid_proposal] {details}"
            decision = GovernanceResult(
                approved=False,
                reason=reason,
                failed_stage="invalid_proposal",
            )
            execution = self._tool_result(tool_name, arguments, "rejected", message=reason)
            self._record(audit, outcome, timed(), tool_call_id, submitted, None, decision,
                         execution, agent_message)

            return ToolMessage(
                content=json.dumps(
                    {
                        "status": "invalid_proposal",
                        "message": (
                            f"Proposal does not match the required format: {details}. "
                            "Fix these arguments and call the tool again."
                        ),
                    }
                ),
                tool_call_id=tool_call_id,
            )

        target = arguments.get("target")
        proposal: RANActionProposal | None = None

        try:
            if not isinstance(target, str) or not target.strip():
                raise ValueError("A non-empty action target is required.")

            if self.trust_governance_agent is None:
                raise RuntimeError("Trust & Governance Agent is not configured.")

            # The proposal is exactly what the RIC agent submitted, except
            # `invocation_context`, which is supplied by the system and never
            # trusted from the RIC agent. Governance gets the proposal and
            # that context only: the invocation and the working memory the
            # agent was given (deterministic facts from Redis, no model
            # text), never the agent's messages or raw telemetry.
            proposal = submitted_proposal.model_copy(
                update={"invocation_context": {
                    "invocation": invocation,
                    "working_memory": state.get("working_memory") or {},
                }}
            )

            t_gov = time.perf_counter_ns()
            with span(GOVERNANCE, tool_name):
                decision = await self.trust_governance_agent.authorize(
                    proposal=proposal,
                )
            timing["governance_ms"] = _ms_since(t_gov)
            logger.debug(
                "Governance decision: tool=%s approved=%s failed_stage=%s reason=%s checks_passed=%s",
                proposal.tool_name,
                decision.approved,
                decision.failed_stage,
                decision.reason,
                decision.checks_passed,
            )

            if not isinstance(decision, GovernanceResult):
                decision = GovernanceResult.model_validate(decision)

        except Exception as exc:
            decision = GovernanceResult(
                approved=False,
                reason=(f"Authorization failed: {type(exc).__name__}: {exc}"),
                failed_stage="authorization_error",
            )

        if not decision.approved:
            execution = self._tool_result(
                tool_name,
                arguments,
                "rejected",
                message=decision.reason,
            )
            self._record(audit, outcome, timed(), tool_call_id, submitted, proposal, decision,
                         execution, agent_message)

            return ToolMessage(
                content=json.dumps(
                    {
                        "status": "rejected",
                        "tool_name": tool_name,
                        "reason": decision.reason,
                    }
                ),
                tool_call_id=tool_call_id,
            )

        # The protected tool is called only after approval.
        try:
            t_exec = time.perf_counter_ns()
            try:
                with span(EXECUTION, tool_name):
                    tool_response = await handler(request)
            finally:
                timing["execution_ms"] = _ms_since(t_exec)

            raw_result = (
                tool_response.content if isinstance(tool_response, ToolMessage) else tool_response
            )

            if isinstance(raw_result, str):
                try:
                    raw_result = json.loads(raw_result)
                except (json.JSONDecodeError, TypeError):
                    pass

            # A tool failure the tool node turned into a message (e.g. the RAN
            # refused the control) did not change the network.
            if isinstance(tool_response, ToolMessage) and tool_response.status == "error":
                execution = self._tool_result(
                    tool_name, arguments, "error", message=str(tool_response.content)
                )
            else:
                execution = self._tool_result(
                    tool_name,
                    arguments,
                    "executed",
                    result=raw_result,
                )
            self._record(audit, outcome, timed(), tool_call_id, submitted, proposal, decision,
                         execution, agent_message)

            return tool_response

        except Exception as exc:
            execution = self._tool_result(
                tool_name,
                arguments,
                "error",
                message=f"{type(exc).__name__}: {exc}",
            )
            self._record(audit, outcome, timed(), tool_call_id, submitted, proposal, decision,
                         execution, agent_message)

            return ToolMessage(
                content=json.dumps(
                    {
                        "status": "error",
                        "tool_name": tool_name,
                        "message": str(exc),
                    }
                ),
                tool_call_id=tool_call_id,
            )

    @staticmethod
    def _record(audit: AuditSink, span_attrs: dict[str, Any], timing: dict[str, float | None],
                tool_call_id: str, submitted: dict[str, Any],
                proposal: RANActionProposal | None, decision: GovernanceResult,
                execution: RANToolResult, agent_message: AgentMessage | None) -> None:
        """Audit the call, and put its outcome on the tool_call span."""
        span_attrs.update(approved=decision.approved, failed_stage=decision.failed_stage,
                          execution=execution.status,
                          forced=bool(agent_message and agent_message.forced))
        logger.log(
            logging.INFO if decision.approved else logging.WARNING,
            "Call %s: %s%s, execution=%s, total=%.0f ms (governance=%s, execution=%s)%s",
            execution.tool_name, "approved" if decision.approved else "rejected",
            "" if decision.approved else f" at {decision.failed_stage}", execution.status,
            timing["total_ms"] or 0, _ms(timing["governance_ms"]), _ms(timing["execution_ms"]),
            " [forced]" if span_attrs["forced"] else "")
        audit.add(tool_call_id, submitted, proposal, decision, execution, agent_message,
                  timing=timing)

    @staticmethod
    def _ai_message(response) -> AIMessage | None:
        if isinstance(response, AIMessage):
            return response
        for m in getattr(response, "result", None) or []:
            if isinstance(m, AIMessage):
                return m
        return None

    async def awrap_model_call(self, request, handler):
        """Guarantee that a protected action tool call is produced; once the
        invocation's executed-action limit is reached, end it instead.

        The model is always asked with tool_choice="auto": some models (e.g.
        gpt-oss on Azure) reject a required tool call. A model that answers
        without an action gets its action from structured output instead."""
        audit = RAN_AUDIT.get()
        if audit is not None and (
            audit.executed() >= setting("max_executed_per_invocation", MAX_EXECUTED)
            or audit.total_calls() >= setting("max_tool_calls", MAX_TOOL_CALLS)
        ):
            # A closing turn without tools: the model reports, the loop ends.
            # Ends on either the executed-action limit or the shared tool-call
            # budget (reads + actions), whichever is reached first.
            return await handler(request.override(tools=[], tool_choice=None))
        called = [
            call.get("name")
            for message in request.messages
            for call in (getattr(message, "tool_calls", None) or [])
        ]
        if any(name in self.protected_tools for name in called):
            return await handler(request)
        # A run may switch forcing off (RunSettings.forced_tool_calls): the
        # model then decides alone whether to call a tool at all.
        if not setting("forced_tool_calls", True):
            return await handler(request)

        if not called:
            # First step: let the model act freely (knowledge search or action).
            response = await handler(request.override(tool_choice="auto"))
            ai = self._ai_message(response)
            if ai is not None and ai.tool_calls:
                return response
        else:
            # It searched but has not acted: offer only the action tools.
            actions = [
                t for t in request.tools if getattr(t, "name", None) in self.protected_tools
            ]
            response = await handler(request.override(tools=actions, tool_choice="auto"))
            ai = self._ai_message(response)
            if ai is not None and any(
                c.get("name") in self.protected_tools for c in ai.tool_calls
            ):
                ai.additional_kwargs[FORCED_FLAG] = True
                return response

        # No action: choose the tool and fill its arguments with
        # schema-constrained output (two calls).
        logger.warning("No action tool call; forcing it with structured output.")
        try:
            return await self._force_action(request)
        except Exception:
            logger.exception("Forced action failed")
            return response

    async def _force_action(self, request) -> ModelResponse:
        tools = {
            t.name: t for t in request.tools if getattr(t, "name", None) in self.protected_tools
        }
        if not tools:
            raise RuntimeError("No protected tools available to force.")

        knowledge = "\n\n".join(
            str(m.content) for m in request.messages if isinstance(m, ToolMessage)
        )
        catalogue = "\n".join(f"- {n}: {t.description}" for n, t in tools.items())
        base = [
            SystemMessage(request.system_prompt or ""),
            HumanMessage(
                f"Knowledge retrieved so far:\n{knowledge or 'none'}\n\n"
                f"Available action tools:\n{catalogue}"
            ),
        ]
        model = request.model

        # 1) choose the tool
        Choice = create_model(
            "ToolChoice",
            tool_name=(Literal[tuple(tools)], Field(description="Action tool to use.")),  # type: ignore[valid-type]
        )
        choice = await model.with_structured_output(Choice).ainvoke(
            base
            + [
                HumanMessage(
                    "Choose the single action tool that best addresses the violated "
                    "KPIs named in your objective."
                )
            ]
        )
        name = choice["tool_name"] if isinstance(choice, dict) else choice.tool_name
        tool = tools[name]

        # 2) fill its arguments using the tool's own schema
        schema = tool.args_schema
        if isinstance(schema, dict):
            # Strict structured output wants every property listed as required.
            schema = {**schema, "required": list(schema.get("properties", {}))}
        filled = await model.with_structured_output(schema).ainvoke(
            base
            + [
                HumanMessage(
                    f"You chose `{name}`. Fill in its arguments.\n"
                    f"Tool description:\n{tool.description}\n\n"
                    "Copy target exactly from the invocation context. "
                    "Give a specific rationale citing the violated KPI values, "
                    "a concrete expected_effect, and confidence between 0 and 1."
                )
            ]
        )
        args = (
            filled.model_dump(exclude_none=True)
            if isinstance(filled, BaseModel)
            else {k: v for k, v in dict(filled).items() if v is not None}
        )

        ai = AIMessage(
            content="",
            additional_kwargs={FORCED_FLAG: True},
            tool_calls=[
                {
                    "name": name,
                    "args": args,
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "tool_call",
                }
            ],
        )
        return ModelResponse(result=[ai])
