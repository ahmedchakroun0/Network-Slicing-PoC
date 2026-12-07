"""Rule-based RIC controller: a classical (non-LLM) baseline for the agents.

It is a drop-in `BaseChatModel` that the RIC agent uses in place of the LLM
(agents/base_ric.py, selected by RunSettings.ric_controller). Everything else
is unchanged: the same Monitoring routing, the same RAN Trust & Governance Agent
gate, the same action tools, the same audit, working memory, verification and
metrics. Only the decision is made by deterministic rules instead of an LLM, so
the comparison isolates the agentic reasoning layer.

The rules first diagnose the cause from the same telemetry the LLM agents see,
then pick the control that matches it (no rule is specific to one scenario):

- Radio degraded (downlink CQI <= 6, i.e. the link has fallen back to QPSK):
  * only queueing delay violated on a slice that is not PRB-saturated: the
    delay comes from retransmissions, so make the link robust (negative MCS
    offset, lower target BLER);
  * otherwise (throughput lost, or the slice is saturated): interference or
    coverage loss, so raise the cell transmit power.
- Radio fine:
  * throughput violated on a PRB-limited slice: raise its PRB share in
    proportion to the deficit, bounded by the safety envelope, the spare PRBs
    of the cell and any slice policy in force;
  * otherwise (a delay-only violation, or no PRB left to add): contention, so
    raise the slice's scheduling priority.

The Non-RT RIC expresses the PRB intent as a slice resource policy, and holds
on a radio problem (no PRB policy fixes it). Either controller holds, with a
reason, when the control it would choose is already in force: repeating it
cannot change anything.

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
    POWER_OFFSET_RANGE_DB,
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
CONTENTION_PRIORITY = 3      # high scheduling priority (1 = highest)

# Radio diagnosis and the radio controls.
LOW_CQI = 6.0                # CQI 1-6 is QPSK: the link has degraded
ROBUST_MCS_OFFSET = -2       # back the MCS off to cut retransmissions
ROBUST_TARGET_BLER = 0.01    # URLLC-grade block error target
POWER_BOOST_DB = POWER_OFFSET_RANGE_DB[1]  # the largest boost the envelope allows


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
            "adjust_link_adaptation": "A lower MCS and BLER target cut HARQ retransmissions, "
                                      "lowering queueing delay on the degraded link.",
            "adjust_power_control": "More transmit power raises SINR and CQI, restoring the "
                                    "MCS and so the throughput and delay.",
        }.get(tool, "The control moves the violated KPIs toward their budgets."),
        "confidence": 1.0,       # deterministic rule
        "evidence_sources": [],
    }


def _num(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _hold(reason: str) -> tuple[None, dict[str, Any]]:
    return None, {"reason": f"Rule-based controller: hold. {reason}"}


def decide_action(invocation: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    """The tool and its full arguments (parameters + reasoning), from rules;
    or (None, {"reason": ...}) to hold.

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

    # Diagnosis, from the same telemetry the LLM agents see.
    cqi = _num(state.get("dl_cqi"))
    radio_degraded = cqi is not None and cqi <= LOW_CQI
    saturated = util >= HIGH_UTILISATION
    throughput_lost = "throughput" in violations
    delay_only = violations == ["queueing_delay"]

    # The PRB share the deficit asks for, with overhead and a minimum step.
    wanted = share * ratio * HEADROOM
    if ratio > 1.0:
        wanted = max(wanted, share + MIN_STEP_PP)

    if agent == "non_rt_ric":
        if radio_degraded:
            return _hold(f"{summary}. The radio link has degraded (CQI {cqi:g}); a PRB "
                         "policy cannot fix a radio problem.")
        # Policy: guarantee at least the current share (so it never conflicts
        # with the share in force) and lift the cap toward what is wanted.
        low = _clamp(round(share), SLICE_POLICY_MIN_RANGE_PCT)
        high = _clamp(round(max(wanted, share + MIN_STEP_PP)), SLICE_POLICY_MAX_RANGE_PCT)
        high = max(high, low)
        if (_num(controls.get("policy_min")) == low
                and _num(controls.get("policy_max")) == high):
            return _hold(f"{summary}. The [{int(low)}, {int(high)}]% policy is already "
                         "in force.")
        args = {
            "target": target, "slice_id": slice_id,
            "min_prb_ratio_pct": int(low), "max_prb_ratio_pct": int(high),
            **_reasoning("update_slice_resource_policy", summary,
                         f"Current share {share:.0f}%; set a [{int(low)}, {int(high)}]% "
                         "PRB policy to guarantee resources for the slice."),
        }
        return "update_slice_resource_policy", args

    # Near-RT RIC, radio degraded.
    if radio_degraded and delay_only and not saturated:
        mcs_offset, bler = _num(controls.get("mcs_offset")), _num(controls.get("target_bler"))
        if (mcs_offset is not None and mcs_offset <= ROBUST_MCS_OFFSET
                and bler is not None and bler <= ROBUST_TARGET_BLER):
            return _hold(f"{summary}. Robust link adaptation (MCS offset {mcs_offset:g}, "
                         f"target BLER {bler:g}) is already in force.")
        args = {
            "target": target, "slice_id": slice_id,
            "mcs_offset": ROBUST_MCS_OFFSET, "target_bler": ROBUST_TARGET_BLER,
            **_reasoning("adjust_link_adaptation", summary,
                         f"The link has degraded (CQI {cqi:g}) while the slice is not "
                         f"PRB-limited (utilisation {util:.2f}): the delay comes from "
                         "retransmissions, so back the MCS off by "
                         f"{-ROBUST_MCS_OFFSET} and target a {ROBUST_TARGET_BLER:g} BLER."),
        }
        return "adjust_link_adaptation", args
    if radio_degraded:
        power = _num(controls.get("power_offset_db"))
        if power is not None and power >= POWER_BOOST_DB:
            return _hold(f"{summary}. The cell already runs at the largest power boost "
                         f"({power:g} dB).")
        args = {
            "target": target, "power_offset_db": POWER_BOOST_DB,
            **_reasoning("adjust_power_control", summary,
                         f"The link has degraded (CQI {cqi:g}) and the slice "
                         + ("lost throughput" if throughput_lost else "is saturated")
                         + f": interference or coverage loss, so raise the cell power by "
                         f"{POWER_BOOST_DB:g} dB."),
        }
        return "adjust_power_control", args

    # Near-RT RIC, radio fine: a PRB deficit if throughput is lost on a
    # PRB-limited slice. Respect a slice policy in force, the safety envelope
    # and the spare PRBs of the cell.
    ceiling = share + spare_pp
    if "policy_max" in controls:
        ceiling = min(ceiling, float(controls["policy_max"]))
    floor = float(controls.get("policy_min", PRB_PERCENTAGE_RANGE[0]))
    new_share = _clamp(min(wanted, ceiling), PRB_PERCENTAGE_RANGE)
    new_share = max(new_share, floor)

    can_add_prb = throughput_lost and saturated and new_share >= share + 0.5
    if can_add_prb:
        args = {
            "target": target, "slice_id": slice_id, "prb_percentage": int(round(new_share)),
            **_reasoning("adjust_prb_allocation", summary,
                         f"The slice is PRB-limited (utilisation {util:.2f}) at a {share:.0f}% "
                         f"share with {spare_prb:.0f} spare PRBs in the cell; raise the share "
                         f"to {int(round(new_share))}%."),
        }
        return "adjust_prb_allocation", args

    # Contention: a delay-only violation (the throughput budget is met), or no
    # PRB left to add. Raise the slice's scheduling priority so it is served
    # first and borrows idle PRBs.
    priority = int(_clamp(CONTENTION_PRIORITY, QOS_PRIORITY_RANGE))
    in_force = _num(controls.get("priority_level"))
    if in_force is not None and in_force <= priority:
        return _hold(f"{summary}. Scheduling priority {in_force:g} is already in force and "
                     "no PRB can be added.")
    why = ("only the queueing delay is violated (the throughput budget is met): the "
           "slice is losing the contention for PRBs"
           if not throughput_lost else
           f"the PRB share cannot grow (utilisation {util:.2f}, {spare_prb:.0f} spare PRBs)")
    args = {
        "target": target, "slice_id": slice_id, "priority_level": priority,
        **_reasoning("adjust_qos_parameters", summary,
                     f"{why[0].upper()}{why[1:]}; set scheduling priority {priority} so the "
                     "slice is served first and borrows idle PRBs."),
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
        # A hold is the rules' decision, not a missed tool call: with forced
        # tool calls on, the middleware's forcing fails here and it keeps the
        # hold. The governance review uses its own model, not this one.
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
        if tool_name is None:
            # Hold: no tool call, so the RIC agent reports no_action.
            return ChatResult(generations=[ChatGeneration(
                message=AIMessage(content=args["reason"]))])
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
