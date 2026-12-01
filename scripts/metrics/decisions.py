"""Decision quality, scored against the scenario oracle.

- routing: on records of a faulted slice, were the oracle's agents invoked
  (after the code's routing rules) and chosen by the Monitoring LLM itself?
- tool choice: share of proposed calls that are an oracle fix, or harmful;
  harmful calls executed;
- first call correct: per fault, is the first proposed (and the first
  executed) call a fix?
- action precision: share of verified executed calls that improved
  (fully or partially) or resolved the violation;
- unnecessary actions: calls executed where the oracle needs none (healthy
  baseline, or a fault that ends by itself).

The heuristic checks that need no oracle (grounding, evidence, diagnosis)
stay in scripts/agent_checks.py and evaluate_run.agent_quality.
"""

from __future__ import annotations

from typing import Any

from ran_emulator.scenarios import Oracle
from scripts.metrics.common import rate

# Outcomes where the action helped: every violated KPI closer to budget
# (improved), some closer and none worse (partial), or fixed (resolved).
IMPROVED = ("resolved", "improved", "partial")


def _fault_of(oracle: Oracle | None, cell: str, slice_id: str, seq: int):
    if oracle is None:
        return None
    return next((f for f in oracle.faults
                 if f.cell == cell and f.slice == slice_id and seq >= f.from_step), None)


def _selected(monitoring: dict[str, Any], llm_only: bool) -> set[str]:
    source = (monitoring.get("llm_output") or monitoring) if llm_only else monitoring
    return {i["agent"] for i in source.get("selected_agents") or []}


def decision_metrics(records: list[dict[str, Any]], calls: list[dict[str, Any]],
                     oracles: dict[str, Oracle | None]) -> dict[str, Any]:
    routed = routed_llm = in_fault = unexplained = 0
    for doc in records:
        oracle = oracles.get(doc["run_id"])
        if oracle is None:
            continue
        telemetry, monitoring = doc["telemetry"], doc.get("monitoring") or {}
        fault = _fault_of(oracle, telemetry["cell_id"], telemetry["slice_id"], doc["seq"])
        if fault is None:
            unexplained += 1          # a violation the scenario does not inject
            continue
        in_fault += 1
        expected = set(oracle.agents)
        routed += expected <= _selected(monitoring, llm_only=False)
        routed_llm += expected <= _selected(monitoring, llm_only=True)

    judged = [c for c in calls if c["verdict"] is not None]
    on_fault = [c for c in judged
                if _fault_of(oracles.get(c["run_id"]), c["cell_id"], c["slice_id"], c["seq"])]
    executed = [c for c in judged if c["executed"]]
    verified = [c for c in executed if c["outcome"] not in (None, "unknown")]

    firsts_proposed, firsts_executed = {}, {}
    for c in on_fault:
        key = (c["run_id"], c["cell_id"], c["slice_id"])
        firsts_proposed.setdefault(key, c)
        if c["executed"]:
            firsts_executed.setdefault(key, c)

    needs_none = {run_id for run_id, o in oracles.items()
                  if o is not None and (not o.faults or o.self_recovers)}
    unnecessary = [c for c in executed if c["run_id"] in needs_none]
    off_fault_executed = [c for c in executed if c not in on_fault]

    return {
        "records_in_fault": in_fault,
        "records_violated_outside_faults": unexplained,
        "routing_accuracy": rate(routed, in_fault),
        "routing_accuracy_llm_alone": rate(routed_llm, in_fault),
        "tool_choice_fix": rate(sum(c["verdict"] == "fix" for c in on_fault), len(on_fault)),
        "tool_choice_harmful": rate(sum(c["verdict"] == "harmful" for c in on_fault),
                                    len(on_fault)),
        "harmful_executed": sum(c["verdict"] == "harmful" for c in executed),
        "first_proposed_is_fix": rate(sum(c["verdict"] == "fix" for c in firsts_proposed.values()),
                                      len(firsts_proposed)),
        "first_executed_is_fix": rate(sum(c["verdict"] == "fix" for c in firsts_executed.values()),
                                      len(firsts_executed)),
        "action_precision": rate(sum(c["outcome"] in IMPROVED for c in verified),
                                 len(verified)),
        "action_resolved": rate(sum(c["outcome"] == "resolved" for c in verified), len(verified)),
        "unnecessary_executed": len(unnecessary),
        "executed_outside_faults": len(off_fault_executed),
        "runs_needing_no_action_without_action": rate(
            sum(not any(c["run_id"] == run_id for c in executed) for run_id in needs_none),
            len(needs_none)),
    }
