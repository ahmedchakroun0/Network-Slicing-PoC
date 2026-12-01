"""Network outcomes: did the faults get fixed, how fast, and at what cost to the network.

Computed from the KPI series of every record (the `steps` collection, healthy
records included) and the scenario's oracle (which slices carry a fault, from
when, whether it ends by itself):

- per fault: first violation, detection (first record the agents handled),
  mitigation (first healthy step after the first violation), time to detect
  and to mitigate in steps, violated steps, relapses after recovery, and
  whether the recovery came from an action (before the fault would have ended
  by itself);
- collateral: PRBs taken from the slices without a fault and the fewest any
  of them held, and violations on them, in total and after the
  first executed action;
- KPI gain of each verified action: how much of the gap to the SLA budget it
  closed;
- flapping: an executed control reverted (back to an earlier value) within
  FLAP_WINDOW steps.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from ran_emulator.scenarios import Oracle
from scripts.metrics.common import distribution, rate
from src.schema.sla import SLA_PROFILES

FLAP_WINDOW = 5   # steps


def fault_rows(run_id: str, steps: list[dict[str, Any]], calls: list[dict[str, Any]],
               oracle: Oracle | None) -> list[dict[str, Any]]:
    """One row per oracle fault of the run (faults.csv)."""
    if oracle is None or not steps:
        return []
    last = max(s["seq"] for s in steps)
    rows = []
    for fault in oracle.faults:
        series = sorted((s for s in steps if s["cell_id"] == fault.cell
                         and s["slice_id"] == fault.slice and s["seq"] >= fault.from_step),
                        key=lambda s: s["seq"])
        first = next((s["seq"] for s in series if s["violations"]), None)
        detected = mitigated = None
        relapses = violated = 0
        if first is not None:
            detected = next((s["seq"] for s in series
                             if s["seq"] >= first and s["outcome"] in ("done", "failed")), None)
            mitigated = next((s["seq"] for s in series
                              if s["seq"] > first and not s["violations"]), None)
            violated = sum(1 for s in series if s["violations"])
            if mitigated is not None:
                previous_ok = True
                for s in series:
                    if s["seq"] <= mitigated:
                        continue
                    if s["violations"] and previous_ok:
                        relapses += 1
                    previous_ok = not s["violations"]
        until = mitigated if mitigated is not None else last
        executed = [c for c in calls if c["executed"] and c["slice_id"] == fault.slice
                    and first is not None and first <= c["seq"] <= until]
        by_itself = fault.until_step is not None and mitigated is not None \
            and mitigated >= fault.until_step
        rows.append({
            "run_id": run_id, "cell_id": fault.cell, "slice_id": fault.slice,
            "cause": fault.cause, "from_step": fault.from_step, "until_step": fault.until_step,
            "first_violation": first, "detected": detected, "mitigated": mitigated,
            "time_to_detect": None if detected is None or first is None else detected - first,
            "time_to_mitigate": None if mitigated is None or first is None else mitigated - first,
            "violation_steps": violated, "relapses": relapses,
            "manifested": first is not None, "recovered": mitigated is not None,
            "recovered_by_action": bool(mitigated is not None and executed and not by_itself),
            "self_recovers": oracle.self_recovers, "actions_executed": len(executed),
            "run_end": last,
        })
    return rows


def collateral(run_id: str, steps: list[dict[str, Any]], calls: list[dict[str, Any]],
               oracle: Oracle | None) -> dict[str, Any]:
    faulted = {(f.cell, f.slice) for f in (oracle.faults if oracle else [])}
    first_action = min((c["seq"] for c in calls if c["executed"]), default=None)
    others = [s for s in steps if (s["cell_id"], s["slice_id"]) not in faulted]
    violated = [s for s in others if s["violations"]]
    after = [s for s in violated if first_action is not None and s["seq"] > first_action]
    # Resources taken: a fix can leave the other slices within SLA today but
    # with far fewer PRBs (no headroom for their own load).
    initial: dict[tuple[str, str], int] = {}
    lowest: dict[tuple[str, str], int] = {}
    for s in others:
        prb = (s.get("telemetry") or {}).get("slice_prb")
        if prb is None:
            continue
        key = (s["cell_id"], s["slice_id"])
        initial.setdefault(key, prb)
        lowest[key] = min(lowest.get(key, prb), prb)
    taken = {f"{cell}/{slice_id}": initial[(cell, slice_id)] - low
             for (cell, slice_id), low in lowest.items() if initial[(cell, slice_id)] > low}
    return {"run_id": run_id, "violation_steps": len(violated),
            "violation_steps_after_first_action": len(after),
            "slices_affected": sorted({s["slice_id"] for s in violated}),
            "steps_observed": len(others),
            # PRBs each slice without a fault lost at its lowest, vs the start.
            "prb_taken": taken,
            "min_prb_other_slices": min(lowest.values(), default=None)}


def _gap(value: float | None, budget: float | None, bound: str) -> float | None:
    if value is None or budget is None:
        return None
    return max(0.0, budget - value) if bound == "min" else max(0.0, value - budget)


def kpi_gain(call: dict[str, Any]) -> float | None:
    """Share of the gap to the budget the action closed, averaged over the
    violated KPIs (1 = fixed, 0 = no change, < 0 = worse)."""
    gains = []
    for kpi, values in (call.get("outcome_kpis") or {}).items():
        term = (SLA_PROFILES.get(call["slice_id"]) or {}).get(kpi)
        if term is None:
            continue
        before = _gap(values.get("before"), values.get("budget"), term.bound)
        after = _gap(values.get("after"), values.get("budget"), term.bound)
        if before and after is not None:
            gains.append((before - after) / before)
    return sum(gains) / len(gains) if gains else None


def reversals(calls: list[dict[str, Any]], window: int = FLAP_WINDOW) -> list[dict[str, Any]]:
    """Executed controls set back to an earlier value within `window` steps."""
    found = []
    by_control: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for c in calls:
        if c["executed"] and c["previous"] is not None:
            by_control[(c["run_id"], c["tool"], c["params"].get("slice_id"))].append(c)
    for control, executed in by_control.items():
        executed.sort(key=lambda c: c["seq"])
        for i, first in enumerate(executed):
            before = json.dumps(first["previous"], sort_keys=True)
            for later in executed[i + 1:]:
                if later["seq"] - first["seq"] > window:
                    break
                if json.dumps(later["current"], sort_keys=True) == before:
                    found.append({"run_id": control[0], "tool": control[1], "slice": control[2],
                                  "set_at": first["seq"], "reverted_at": later["seq"]})
                    break
    return found


def outcome_metrics(faults: list[dict[str, Any]], collaterals: list[dict[str, Any]],
                    calls: list[dict[str, Any]]) -> dict[str, Any]:
    manifested = [f for f in faults if f["manifested"]]
    needs_action = [f for f in manifested if not f["self_recovers"]]
    executed = [c for c in calls if c["executed"]]
    gains: dict[str, list[float]] = defaultdict(list)
    for c in executed:
        gain = kpi_gain(c)
        if gain is not None:
            gains[c["tool"]].append(gain)
    flaps = reversals(calls)
    return {
        "faults": len(faults),
        "faults_manifested": len(manifested),
        "recovered": rate(sum(f["recovered"] for f in manifested), len(manifested)),
        "recovered_by_action": rate(sum(f["recovered_by_action"] for f in needs_action),
                                    len(needs_action)),
        "time_to_detect_steps": distribution([f["time_to_detect"] for f in manifested]),
        "time_to_mitigate_steps": distribution([f["time_to_mitigate"] for f in manifested]),
        "violation_steps_per_fault": distribution([f["violation_steps"] for f in manifested]),
        "relapses": sum(f["relapses"] for f in manifested),
        "collateral_violation_steps": sum(c["violation_steps"] for c in collaterals),
        # PRBs taken from the slices without a fault (most lost by one slice,
        # summed over runs), and the fewest any of them held.
        "collateral_prb_taken": sum(max(c.get("prb_taken", {}).values(), default=0)
                                    for c in collaterals),
        "collateral_min_prb": min((c["min_prb_other_slices"] for c in collaterals
                                   if c.get("min_prb_other_slices") is not None), default=None),
        "collateral_after_first_action": sum(c["violation_steps_after_first_action"]
                                             for c in collaterals),
        "kpi_gain": {"all": distribution([g for v in gains.values() for g in v]),
                     **{tool: distribution(v) for tool, v in sorted(gains.items())}},
        "reversals": {"count": len(flaps), "executed": len(executed),
                      "window_steps": FLAP_WINDOW, "events": flaps},
    }
