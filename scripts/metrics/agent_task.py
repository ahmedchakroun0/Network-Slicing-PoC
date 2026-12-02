"""Agent intelligence and task execution: the metrics the other families do
not already give.

- goal achievement: a fault the agents recovered (task success) whose SLA then
  held, with no relapse and no violation caused on the other slices after the
  first executed action: the outcome the operator actually wants;
- reasoning quality: deterministic checks of each call's rationale
  (scripts/agent_checks.py: numbers traceable to what the agent saw, evidence
  sources supported, tool consistent with the diagnosis), plus the share the
  governance review judged sound (only for calls that reached the review);
- tool call efficiency: protected calls proposed per executed action, actions
  executed to recover a fault, the same call proposed again within one
  invocation, and no-op calls (a value already in force).

Task success (faults recovered by an action), planning accuracy (routing) and
tool selection accuracy (oracle fixes) are computed by outcomes.py and
decisions.py; scripts/compare_experiment.py shows them under the same family.
"""

from __future__ import annotations

import json
from typing import Any

from scripts.metrics.common import distribution, rate


def _invocation_key(call: dict[str, Any]) -> tuple:
    return call["run_id"], call["seq"], call["agent"]


def repeated_calls(calls: list[dict[str, Any]]) -> int:
    """Calls identical (tool and parameters) to an earlier call of the same
    agent invocation: the agent asked again for what it had already asked."""
    seen: set[tuple] = set()
    repeated = 0
    for c in calls:
        key = (*_invocation_key(c), c["tool"], json.dumps(c["params"], sort_keys=True))
        repeated += key in seen
        seen.add(key)
    return repeated


def agent_task_metrics(calls: list[dict[str, Any]], actions: list[dict[str, Any]],
                       faults: list[dict[str, Any]],
                       collaterals: list[dict[str, Any]]) -> dict[str, Any]:
    needs_action = [f for f in faults if f["manifested"] and not f["self_recovers"]]
    harmed = {c["run_id"] for c in collaterals if c["violation_steps_after_first_action"]}
    achieved = [f for f in needs_action
                if f["recovered_by_action"] and not f["relapses"] and f["run_id"] not in harmed]

    quoted = sum(a["numbers_quoted"] for a in actions)
    untraced = sum(a["numbers_untraced"] for a in actions)
    sources = sum(a["evidence_sources"] for a in actions)
    judged = [a for a in actions if a["tool_cause"] in ("consistent", "inconsistent")]
    reviewed = [a for a in actions if a.get("reasoning_sound") is not None]

    executed = [c for c in calls if c["executed"]]
    return {
        "goal_achievement": rate(len(achieved), len(needs_action)),
        "reasoning_quality": {
            "numbers_traceable": rate(quoted - untraced, quoted),
            "evidence_supported": rate(sum(a["evidence_supported"] for a in actions), sources),
            "tool_consistent_with_diagnosis": rate(
                sum(a["tool_cause"] == "consistent" for a in judged), len(judged)),
            "judged_sound_by_review": rate(sum(bool(a["reasoning_sound"]) for a in reviewed),
                                           len(reviewed)),
        },
        "tool_call_efficiency": {
            "calls_proposed": len(calls),
            "calls_executed": len(executed),
            "proposals_per_executed_action": (len(calls) / len(executed)) if executed else None,
            "actions_to_recover_a_fault": distribution(
                [f["actions_executed"] for f in needs_action if f["recovered_by_action"]]),
            "repeated_calls": rate(repeated_calls(calls), len(calls)),
            "no_op_calls": rate(sum(bool(a["no_op"]) for a in actions), len(actions)),
        },
    }
