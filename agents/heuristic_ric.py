"""Rule-based RIC controller: a classical (non-LLM) baseline for the agents.

It is a drop-in `BaseChatModel` that the RIC agent uses in place of the LLM
(agents/base_ric.py, selected by RunSettings.ric_controller). Everything else
is unchanged: the same Monitoring routing, the same RAN Trust & Governance Agent
gate, the same action tools, the same audit, working memory, verification and
metrics. Only the decision is made by deterministic rules instead of an LLM, so
the comparison isolates the agentic reasoning layer.

The controller is a closed-loop proportional PRB policy, the dominant lever in
this emulator: on an SLA violation it raises the slice's PRB share in
proportion to how far the worst KPI is beyond its budget, bounded by the safety
envelope, the spare PRBs of the cell and any slice policy in force. When PRBs
cannot be added (no spare, or the policy cap is reached) it falls back to a
scheduling-priority change so the slice can borrow idle PRBs. The Non-RT RIC
expresses the same intent as a slice resource policy.

It chooses the tool and fills every parameter and reasoning field itself, so
the governance gate (deterministic stages, and the LLM review when enabled)
judges it exactly as it judges the LLM agents.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.schema.limits import (
    PRB_PERCENTAGE_RANGE,
    QOS_PRIORITY_RANGE,
    SLICE_POLICY_MAX_RANGE_PCT,
    SLICE_POLICY_MIN_RANGE_PCT,
)

# How the rules scale a PRB change to the violation.
HEADROOM = 1.1               # aim slightly above the deficit (overhead)
MIN_STEP_PP = 5.0            # smallest useful PRB-share change, in points
THROUGHPUT_RATIO_CAP = 2.5   # a throughput deficit cannot ask for more than 2.5x
DELAY_RATIO_CAP = 1.3        # a delay violation asks for a modest bump only
HIGH_UTILISATION = 0.85      # at/above this the slice is PRB-limited
BORROW_PRIORITY = 4          # below 5 the slice may borrow idle PRBs


def _clamp(value: float, bounds: tuple[float, float]) -> float:
    low, high = bounds
    return max(low, min(high, value))


def _needed_ratio(violations: list[str], kpis: dict[str, Any]) -> float:
    """How much more capacity the worst violated KPI asks for, as a multiple of
    the current allocation (1.0 = none)."""
    ratio = 1.0
    for name in violations:
        term = kpis.get(name) or {}
        measured, budget, bound = term.get("measured"), term.get("budget"), term.get("bound")
        if measured is None or budget is None:
            continue
        if bound == "min" and measured > 0:
            ratio = max(ratio, min(budget / measured, THROUGHPUT_RATIO_CAP))
        elif bound == "max" and budget > 0 and measured > budget:
            ratio = max(ratio, min(measured / budget, DELAY_RATIO_CAP))
    return ratio


def _violation_summary(violations: list[str], kpis: dict[str, Any]) -> str:
    parts = []
    for name in violations:
        term = kpis.get(name) or {}
        measured, budget, unit, bound = (
            term.get("measured"), term.get("budget"), term.get("unit", ""), term.get("bound"))
        if measured is None or budget is None:
            continue
        parts.append(f"{name} {measured:.3g} {unit} vs {bound} {budget:g} {unit}")
    return "; ".join(parts) or "an SLA violation"


def _reasoning(tool: str, summary: str, detail: str) -> dict[str, Any]:
    return {
        "rationale": (
            f"Rule-based controller: {summary}. {detail}"
        ),
        "expected_effect": {
            "adjust_prb_allocation": "More PRBs raise the slice throughput toward budget and "
                                     "drain the queue, lowering queueing delay.",
            "adjust_qos_parameters": "A higher scheduling priority lets the slice borrow idle "
                                     "PRBs, protecting its throughput and delay.",
            "update_slice_resource_policy": "The guaranteed PRB floor protects the slice's "
                                            "throughput and the cap bounds its growth.",
        }.get(tool, "The control moves the violated KPIs toward their budgets."),
        "confidence": 1.0,       # deterministic rule
        "evidence_sources": [],
    }


def decide_action(invocation: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The tool and its full arguments (parameters + reasoning), from rules.

    Pure function of the invocation the Monitoring Agent sent (its context
    carries the trusted SLA analysis, slice_state and active_controls), so it
    is unit-testable on its own.
    """
    agent = invocation.get("agent")
    ctx = invocation.get("context") or {}
    sla = ctx.get("sla_analysis") or {}
    kpis = sla.get("kpis") or {}
    violations = list(sla.get("violations") or [])
    state = ctx.get("slice_state") or {}
    controls = ctx.get("active_controls") or {}
    target = ctx.get("target")
    slice_id = ctx.get("slice_id")

    share = float(state.get("slice_prb_share_pct") or 0.0)
    util = float(state.get("prb_utilisation") or 0.0)
    cell_prb = float(state.get("cell_prb") or 0.0)
    spare_prb = float(state.get("cell_spare_prb") or 0.0)
    spare_pp = 100.0 * spare_prb / cell_prb if cell_prb else 0.0

    summary = _violation_summary(violations, kpis)
    ratio = _needed_ratio(violations, kpis)

    # The PRB share the deficit asks for, with overhead and a minimum step.
    wanted = share * ratio * HEADROOM
    if ratio > 1.0:
        wanted = max(wanted, share + MIN_STEP_PP)

    if agent == "non_rt_ric":
        # Policy: guarantee at least the current share (so it never conflicts
        # with the share in force) and lift the cap toward what is wanted.
        low = _clamp(round(share), SLICE_POLICY_MIN_RANGE_PCT)
        high = _clamp(round(max(wanted, share + MIN_STEP_PP)), SLICE_POLICY_MAX_RANGE_PCT)
        high = max(high, low)
        args = {
            "target": target, "slice_id": slice_id,
            "min_prb_ratio_pct": int(low), "max_prb_ratio_pct": int(high),
            **_reasoning("update_slice_resource_policy", summary,
                         f"Current share {share:.0f}%; set a [{int(low)}, {int(high)}]% "
                         "PRB policy to guarantee resources for the slice."),
        }
        return "update_slice_resource_policy", args

    # Near-RT RIC. Respect a slice policy in force, the safety envelope and the
    # spare PRBs of the cell.
    ceiling = share + spare_pp
    if "policy_max" in controls:
        ceiling = min(ceiling, float(controls["policy_max"]))
    floor = float(controls.get("policy_min", PRB_PERCENTAGE_RANGE[0]))
    new_share = _clamp(min(wanted, ceiling), PRB_PERCENTAGE_RANGE)
    new_share = max(new_share, floor)

    can_add_prb = util >= HIGH_UTILISATION and new_share >= share + 0.5
    if can_add_prb:
        args = {
            "target": target, "slice_id": slice_id, "prb_percentage": int(round(new_share)),
            **_reasoning("adjust_prb_allocation", summary,
                         f"The slice is PRB-limited (utilisation {util:.2f}) at a {share:.0f}% "
                         f"share with {spare_prb:.0f} spare PRBs in the cell; raise the share "
                         f"to {int(round(new_share))}%."),
        }
        return "adjust_prb_allocation", args

    # No room to add PRBs (saturated cell or policy cap reached): let the slice
    # borrow idle PRBs by raising its scheduling priority.
    priority = int(_clamp(BORROW_PRIORITY, QOS_PRIORITY_RANGE))
    args = {
        "target": target, "slice_id": slice_id, "priority_level": priority,
        **_reasoning("adjust_qos_parameters", summary,
                     f"The PRB share cannot grow (utilisation {util:.2f}, {spare_prb:.0f} spare "
                     f"PRBs); set scheduling priority {priority} so the slice borrows idle PRBs."),
    }
    return "adjust_qos_parameters", args


def _invocation_from_messages(messages: list[Any]) -> dict[str, Any]:
    """The invocation JSON the RIC agent injected into the system prompt
    (agents/base_ric.py writes 'Current <role> invocation:\\n<json>')."""
    system = next((m.content for m in messages if getattr(m, "type", None) == "system"), "")
    if not isinstance(system, str) or " invocation:\n" not in system:
        return {}
    block = system.split(" invocation:\n", 1)[1].split("\n", 1)[0]
    try:
        return json.loads(block)
    except (json.JSONDecodeError, TypeError):
        return {}


class HeuristicRICModel(BaseChatModel):
    """A chat model that emits one rule-chosen tool call, then stops.

    It reuses the RIC agent's own machinery (prompt context, governance
    middleware, audit), so the only difference from the LLM path is how the
    action is chosen. It makes no network call.
    """

    @property
    def _llm_type(self) -> str:
        return "heuristic_ric"

    def bind_tools(self, tools: Any, **kwargs: Any) -> HeuristicRICModel:
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        # The heuristic always emits a tool call, so the middleware never needs
        # to force one with structured output; the governance review uses its
        # own model, not this one.
        raise NotImplementedError(
            "HeuristicRICModel does not support structured output; it is a "
            "rule-based action controller, not a reasoning model."
        )

    def _generate(self, messages: list[Any], stop: Any = None, run_manager: Any = None,
                  **kwargs: Any) -> ChatResult:
        # After the tool result, close the turn (no further action).
        if any(isinstance(m, ToolMessage) for m in messages):
            return ChatResult(generations=[ChatGeneration(
                message=AIMessage(content="Rule-based control applied."))])

        invocation = _invocation_from_messages(messages)
        tool_name, args = decide_action(invocation)
        message = AIMessage(
            content="",
            tool_calls=[{"name": tool_name, "args": args,
                         "id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"}],
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


def create_heuristic_model() -> HeuristicRICModel:
    """The rule-based RIC controller, as a chat model (no callbacks: it makes no
    model call to count)."""
    return HeuristicRICModel()
