"""Oracle calibration (scripts/calibrate_oracle.py): verdicts and rule derivation."""

from ran_emulator.scenarios import FaultSpec
from scripts.calibrate_oracle import _rules, judge

FAULT = FaultSpec(cell="bs2", slice="eMBB", kpis=["throughput"], cause="prb_starvation")


def _ep(fault_flags, severity, others=(False,) * 8):
    return {"flags": {"eMBB": list(fault_flags), "MTC": list(others)},
            "severity": list(severity)}


def test_judge():
    base = _ep([True] * 8, [5.0] * 8)
    assert judge(base, _ep([True, False] + [False] * 6, [1.0] * 8), "eMBB") == "fix"
    assert judge(base, _ep([True] * 8, [6.0] * 8), "eMBB") == "harmful"        # further away
    assert judge(base, _ep([True] * 8, [5.0] * 8, [True] + [False] * 7), "eMBB") == "harmful"
    assert judge(base, _ep([True] * 8, [5.2] * 8), "eMBB") == "neutral"
    assert judge(base, None, "eMBB") == "refused"
    # The fault ends by itself early: the action did not fix it.
    healed = _ep([True] + [False] * 7, [1.0] * 8)
    assert judge(healed, _ep([False] * 8, [1.0] * 8), "eMBB") == "neutral"


def test_rules_from_a_grid():
    table = {("adjust_prb_allocation", "prb_percentage", v): [verdict] * 3
             for v, verdict in [(20, "harmful"), (40, "neutral"), (60, "neutral"),
                                (70, "fix"), (80, "fix")]}
    table[("update_slice_resource_policy", "min_prb_ratio_pct", 60)] = ["neutral"] * 3
    table[("update_slice_resource_policy", "min_prb_ratio_pct", 70)] = ["fix"] * 3
    table[("update_slice_resource_policy", "min_prb_ratio_pct", 80)] = ["refused"] * 3
    table[("optimize_scheduler", "scheduler", "waterfilling")] = ["harmful", "neutral", "neutral"]
    fixes = {(r.tool, r.min, r.max) for r in _rules(FAULT, table, "fix")}
    assert fixes == {("adjust_prb_allocation", 70, None),
                     ("update_slice_resource_policy", 70, None)}   # 80 is refused, not a limit
    harmful = _rules(FAULT, table, "harmful")
    assert {(r.tool, r.max, r.equals) for r in harmful} == {
        ("adjust_prb_allocation", 20, None), ("optimize_scheduler", None, "waterfilling")}
    assert all(r.slice == "eMBB" for r in harmful if r.tool != "optimize_scheduler")
