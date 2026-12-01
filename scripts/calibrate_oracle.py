"""Calibrate each scenario's oracle on the emulator: which single actions fix
the fault, and which make things worse.

    poetry run python scripts/calibrate_oracle.py                     # every scenario, print
    poetry run python scripts/calibrate_oracle.py embb_prb_starvation --write

For every scenario with a fault (ran_emulator/scenarios/*.json) and every seed,
the emulator runs in-process, as in a closed-loop run: the records of steps
0..k are produced (k = the fault's first step, where an agent would act), one
candidate action is applied, and the next H steps are observed. The same run
without any action is the baseline. A candidate is:

    fix       the fault's KPIs are back within SLA within R steps and stay
              within SLA for at least STAY of the remaining window, while the
              baseline is still violated after R steps (the action, not the
              trace, fixed it)
    harmful   the fault slice further from its budget than the baseline (mean
              budget ratio of its KPIs WORSE_BY higher) or violated on more
              steps, or new violations on another slice of the cell
    neutral   otherwise

A candidate is a fix of the scenario when it is a fix on EVERY seed, and
harmful when it is harmful on ANY seed. The grid covers each tool's range
(src/schema/limits.py) one parameter at a time; numeric results become
min/max rules, the scheduler an `equals` rule. With --write, the oracle's
`fixes` and `harmful` are replaced and the calibration recorded in
`oracle.calibration`; faults, agents and notes are kept.

What it does not capture: combinations of actions, and actions taken later
in the fault (from a state other agents already changed). The judgement of a
live run's calls (scripts/metrics/calls.py) is against these single-action
rules, on the values the RAN applied.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agents.monitoring_agent import MonitoringAgent
from ran_emulator.engine import ControlError, Emulator
from ran_emulator.scenarios import SCENARIO_DIR, ActionRule, FaultSpec, Scenario, load_scenario
from ran_emulator.traces import TraceBank
from src.schema.sla import budget_ratio

HORIZON = 8          # steps observed after the action
RESOLVE_WITHIN = 3   # the fault must be fixed within this many steps
STAY = 0.8           # share of the remaining window that must stay within SLA
WORSE_BY = 0.10      # relative increase of the fault's distance to budget = harmful
RATIO_CAP = 20.0     # a KPI measured at zero is "infinitely" far: capped
SEEDS = (1, 2, 3)    # the seeds of the experiments (experiments/*.yaml)

# Candidate values per tool parameter (one parameter varied at a time).
SLICE_TOOLS: dict[str, dict[str, list[Any]]] = {
    "adjust_prb_allocation": {"prb_percentage": [20, 30, 40, 50, 60, 70, 80, 90]},
    "update_slice_resource_policy": {"min_prb_ratio_pct": [20, 30, 40, 50, 60, 70, 80]},
    "adjust_qos_parameters": {"priority_level": list(range(1, 11))},
    "adjust_link_adaptation": {"mcs_offset": list(range(-5, 6)),
                               "target_bler": [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]},
}
CELL_TOOLS: dict[str, dict[str, list[Any]]] = {
    "optimize_scheduler": {"scheduler": ["round_robin", "waterfilling", "proportional_fair"]},
    "adjust_power_control": {"power_offset_db": list(range(-6, 7))},
    "optimize_handover": {"handover_margin_db": [0, 2, 4, 6, 8, 10]},
}
# Defaults of the parameters a tool sets together with the varied one.
DEFAULTS = {"target_bler": 0.1, "mcs_offset": 0, "max_prb_ratio_pct": 100}


def _apply(emu: Emulator, cell: str, slice_id: str, tool: str, params: dict[str, Any]) -> None:
    calls: dict[str, Callable[[], Any]] = {
        "adjust_prb_allocation": lambda: emu.set_prb(cell, slice_id, params["prb_percentage"]),
        "update_slice_resource_policy": lambda: emu.set_policy(
            cell, slice_id, params["min_prb_ratio_pct"],
            params.get("max_prb_ratio_pct", DEFAULTS["max_prb_ratio_pct"])),
        "adjust_qos_parameters": lambda: emu.set_qos(cell, slice_id, params["priority_level"]),
        "adjust_link_adaptation": lambda: emu.set_link_adaptation(
            cell, slice_id, params.get("mcs_offset", DEFAULTS["mcs_offset"]),
            params.get("target_bler", DEFAULTS["target_bler"])),
        "optimize_scheduler": lambda: emu.set_scheduler(cell, params["scheduler"]),
        "adjust_power_control": lambda: emu.set_power(cell, params["power_offset_db"]),
        "optimize_handover": lambda: emu.set_handover(cell, params["handover_margin_db"]),
    }
    calls[tool]()


def _episode(bank: TraceBank, scenario: Scenario, fault: FaultSpec,
             action: tuple[str, dict[str, Any]] | None) -> dict[str, Any]:
    """For the H steps after the action step: violation flags per slice (for
    the fault slice, of the fault's KPIs; for the others, of any KPI) and the
    fault slice's distance to budget (worst budget ratio of its KPIs)."""
    emu = Emulator(bank, scenario)
    # The agents see the fault from its first step after the warm-up.
    act_at = max(fault.from_step, scenario.warmup_steps)
    for _ in range(act_at + 1):
        emu.step()
    if action is not None:
        _apply(emu, fault.cell, fault.slice, *action)
    flags: dict[str, list[bool]] = {}
    severity: list[float] = []
    for _ in range(HORIZON):
        for record in emu.step().records:
            if record.cell_id != fault.cell:
                continue
            analysis = MonitoringAgent.analyze_sla(record)
            if record.slice_id == fault.slice:
                bad = any(v in fault.kpis for v in analysis.violations)
                ratios = [min(budget_ratio(k.measured, k.budget, k.bound), RATIO_CAP)
                          for name, k in analysis.kpis.items()
                          if name in fault.kpis and k.measured is not None and k.bound]
                severity.append(max(ratios, default=0.0))
            else:
                bad = bool(analysis.violations)
            flags.setdefault(record.slice_id, []).append(bad)
    return {"flags": flags, "severity": severity}


def _resolved_by(flags: list[bool]) -> bool:
    first = next((i for i, bad in enumerate(flags) if not bad), None)
    if first is None or first >= RESOLVE_WITHIN:
        return False
    rest = flags[first:]
    return sum(not bad for bad in rest) >= STAY * len(rest)


def judge(base: dict[str, Any], run: dict[str, Any] | None, fault_slice: str) -> str:
    if run is None:
        return "refused"
    fault_base, fault_run = base["flags"][fault_slice], run["flags"][fault_slice]
    if _resolved_by(fault_run) and not _resolved_by(fault_base):
        return "fix"
    others_base = sum(sum(f) for s, f in base["flags"].items() if s != fault_slice)
    others_run = sum(sum(f) for s, f in run["flags"].items() if s != fault_slice)
    mean_base = sum(base["severity"]) / len(base["severity"])
    mean_run = sum(run["severity"]) / len(run["severity"])
    if (sum(fault_run) > sum(fault_base) or others_run > others_base
            or mean_run > mean_base * (1 + WORSE_BY)):
        return "harmful"
    return "neutral"


def candidates(fault: FaultSpec) -> list[tuple[str, str, Any]]:
    out = []
    for tools in (SLICE_TOOLS, CELL_TOOLS):
        for tool, grid in tools.items():
            for param, values in grid.items():
                out += [(tool, param, v) for v in values]
    return out


def calibrate(bank: TraceBank, scenario: Scenario, seeds: tuple[int, ...] = SEEDS
              ) -> dict[str, Any]:
    """Per fault, per candidate: the verdict on every seed."""
    results: dict[str, Any] = {}
    for fault in scenario.oracle.faults if scenario.oracle else []:
        table: dict[tuple[str, str, Any], list[str]] = {}
        for seed in seeds:
            seeded = scenario.model_copy(update={"seed": seed})
            base = _episode(bank, seeded, fault, None)
            for tool, param, value in candidates(fault):
                try:
                    run = _episode(bank, seeded, fault, (tool, {param: value}))
                except (ControlError, ValueError):
                    run = None
                table.setdefault((tool, param, value), []).append(judge(base, run, fault.slice))
        results[f"{fault.cell}/{fault.slice}"] = {"fault": fault, "table": table}
    return results


def _verdict(per_seed: list[str]) -> str:
    if all(v == "refused" for v in per_seed):
        return "refused"            # the RAN never applies it: no rule covers it
    if "harmful" in per_seed:
        return "harmful"
    if all(v == "fix" for v in per_seed):
        return "fix"
    return "neutral"


def _rules(fault: FaultSpec, table: dict[tuple[str, str, Any], list[str]],
           wanted: str) -> list[ActionRule]:
    """Contiguous runs of `wanted` values at one end of a numeric grid become
    a min or max rule; anything else (interior runs, scheduler) one rule per
    value range or value."""
    slice_tools = set(SLICE_TOOLS)
    rules: list[ActionRule] = []
    by_param: dict[tuple[str, str], list[tuple[Any, str]]] = {}
    for (tool, param, value), per_seed in table.items():
        by_param.setdefault((tool, param), []).append((value, _verdict(per_seed)))
    for (tool, param), results in by_param.items():
        target = {"slice": fault.slice} if tool in slice_tools else {}
        hits = [v for v, verdict in results if verdict == wanted]
        if not hits:
            continue
        if isinstance(hits[0], str):
            rules += [ActionRule(tool=tool, param=param, equals=v, **target) for v in hits]
            continue
        # Values the RAN refuses cannot be proposed successfully: a run of
        # hits that reaches them extends to the end of the range.
        values = sorted(v for v, verdict in results if verdict != "refused")
        # Split the hits into contiguous runs over the grid.
        runs: list[list[Any]] = []
        for v in values:
            if v in hits and runs and values.index(v) - values.index(runs[-1][-1]) == 1:
                runs[-1].append(v)
            elif v in hits:
                runs.append([v])
        for run in runs:
            low = None if run[0] == values[0] else run[0]
            high = None if run[-1] == values[-1] else run[-1]
            rules.append(ActionRule(tool=tool, param=param, min=low, max=high, **target))
    return rules


def _print(name: str, results: dict[str, Any]) -> None:
    for where, found in results.items():
        print(f"\n== {name}: fault on {where} ({found['fault'].cause})")
        rows: dict[tuple[str, str], list[str]] = {}
        for (tool, param, value), per_seed in found["table"].items():
            mark = {"fix": "F", "harmful": "H", "neutral": ".", "refused": "x"}
            rows.setdefault((tool, param), []).append(
                f"{value}:{''.join(mark[v] for v in per_seed)}")
        for (tool, param), cells in rows.items():
            print(f"  {tool}.{param:20s} {'  '.join(cells)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenarios", nargs="*",
                        help="Scenario names (default: every scenario with a fault).")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--write", action="store_true",
                        help="Replace the oracle's fixes and harmful rules in the scenario files.")
    args = parser.parse_args()

    bank = TraceBank.load()
    names = args.scenarios or sorted(p.stem for p in SCENARIO_DIR.glob("*.json"))
    print("per value, one letter per seed: F fix, H harmful, . neutral, x refused by the RAN")
    for name in names:
        scenario = load_scenario(name)
        oracle = scenario.oracle
        if oracle is None or not oracle.faults or oracle.self_recovers:
            print(f"\n== {name}: no fault to fix (skipped)")
            continue
        results = calibrate(bank, scenario, tuple(args.seeds))
        _print(name, results)
        if not args.write:
            continue
        # One fault per scenario today; the rules of every fault are merged.
        fixes = [r for f in results.values() for r in _rules(f["fault"], f["table"], "fix")]
        harmful = [r for f in results.values()
                   for r in _rules(f["fault"], f["table"], "harmful")]
        path = SCENARIO_DIR / f"{name}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["oracle"]["fixes"] = [r.model_dump(exclude_none=True) for r in fixes]
        data["oracle"]["harmful"] = [r.model_dump(exclude_none=True) for r in harmful]
        data["oracle"]["calibration"] = {
            "by": "scripts/calibrate_oracle.py", "at": datetime.now(UTC).date().isoformat(),
            "seeds": list(args.seeds), "horizon_steps": HORIZON,
            "resolve_within_steps": RESOLVE_WITHIN, "stay_share": STAY,
            "worse_by": WORSE_BY,
            "min_slice_prb": scenario.min_slice_prb,
        }
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"  -> wrote {len(fixes)} fix and {len(harmful)} harmful rules to {path}")


if __name__ == "__main__":
    main()
