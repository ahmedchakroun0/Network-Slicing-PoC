"""Reproducibility: do repeats of the same configuration behave the same?

Runs with the same config_hash (scenario, seed, steps and settings: see
scripts/run_loop.py) are repeats. Within each group of two or more:

- decision agreement per record (cell, slice, step) on each dimension of
  scripts/stability.py (situation, agents, tools proposed and executed,
  executed parameters, governance outcome), plus whether the agents were
  invoked at all: Fleiss' kappa and the exact-match rate (all repeats equal);
- executed-action overlap: mean pairwise Jaccard of the sets of executed
  (step, slice, tool, parameters);
- outcome agreement: faults recovered in every repeat or in none, and the
  spread of the time to mitigate;
- spread (coefficient of variation) of record latency, tokens per run and the
  KPI trajectories (throughput per UE, queueing delay) across repeats.

The emulator is deterministic for a seed (tests/emulator), so KPI spread comes
from different agent actions, not from the network.
"""

from __future__ import annotations

import itertools
import json
from collections import Counter, defaultdict
from typing import Any

from scripts.metrics.common import distribution, spread

INVOKED = "invoked"
KPI_FIELDS = ("dl_throughput_per_ue_mbps", "queueing_delay_ms")


def fleiss_kappa(items: list[list[str]]) -> float | None:
    """Fleiss' kappa of categorical ratings: items x raters (same number of
    raters per item). 1 = perfect agreement, 0 = chance level."""
    items = [ratings for ratings in items if len(ratings) >= 2]
    if not items or len({len(r) for r in items}) != 1:
        return None
    n = len(items[0])
    categories = sorted({c for ratings in items for c in ratings})
    totals = Counter(c for ratings in items for c in ratings)
    p_e = sum((totals[c] / (len(items) * n)) ** 2 for c in categories)
    p_bar = sum((sum(v * v for v in Counter(r).values()) - n) / (n * (n - 1))
                for r in items) / len(items)
    if p_e == 1.0:
        return 1.0                     # one category everywhere: complete agreement
    return (p_bar - p_e) / (1 - p_e)


def _jaccard(a: set, b: set) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def _ratings(dimension: str, per_run: dict[str, Any], run_ids: list[str]) -> list[str]:
    """One rating per repeat; a record the agents did not handle rates '-'."""
    if dimension == INVOKED:
        return ["yes" if per_run[r] else "no" for r in run_ids]
    return [per_run[r][dimension] if per_run[r] else "-" for r in run_ids]


def groups_of(runs: list[dict[str, Any]]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for run in runs:
        key = (run.get("config") or {}).get("config_hash")
        if key:
            groups[key].append(run["_id"])
    return {key: sorted(ids) for key, ids in groups.items() if len(ids) >= 2}


def reproducibility(runs: list[dict[str, Any]], records: list[dict[str, Any]],
                    steps: dict[str, list[dict[str, Any]]], calls: list[dict[str, Any]],
                    faults: list[dict[str, Any]]) -> dict[str, Any]:
    # Imported here: scripts.stability imports scripts.evaluate_run, which imports this.
    from scripts.stability import DIMENSIONS, signatures

    labels = {r["_id"]: r.get("config") or {} for r in runs}
    out: dict[str, Any] = {}
    for key, run_ids in groups_of(runs).items():
        config = labels[run_ids[0]]
        # Every record seen in a run: (cell, slice, seq) -> run -> signature.
        sig: dict[tuple, dict[str, dict[str, str]]] = defaultdict(dict)
        for doc in records:
            if doc["run_id"] in run_ids:
                t = doc["telemetry"]
                sig[(t["cell_id"], t["slice_id"], doc["seq"])][doc["run_id"]] = signatures(doc)
        for run_id in run_ids:
            for s in steps.get(run_id, []):
                sig[(s["cell_id"], s["slice_id"], s["seq"])].setdefault(run_id, None)
        # Only items every repeat reached (a stopped run is shorter).
        items = {k: v for k, v in sig.items() if set(v) == set(run_ids)}

        agreement = {}
        for dimension in (INVOKED, *DIMENSIONS):
            table = [_ratings(dimension, per_run, run_ids) for per_run in items.values()]
            agreement[dimension] = {
                "fleiss_kappa": fleiss_kappa(table),
                "exact_match": (sum(len(set(r)) == 1 for r in table) / len(table)
                                if table else None),
                "items": len(table),
            }

        executed = {r: {(c["seq"], c["slice_id"], c["tool"], json.dumps(c["params"], sort_keys=True))
                        for c in calls if c["run_id"] == r and c["executed"]} for r in run_ids}
        pairs = [_jaccard(executed[a], executed[b]) for a, b in itertools.combinations(run_ids, 2)]

        by_fault: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
        for f in faults:
            if f["run_id"] in run_ids:
                by_fault[(f["cell_id"], f["slice_id"], f["cause"])].append(f)
        recovered_agree = [len({f["recovered"] for f in fs}) == 1 for fs in by_fault.values()]

        record_ms = {r: [s["ms"] for s in steps.get(r, []) if s.get("ms") is not None]
                     for r in run_ids}
        tokens = {r: sum((d.get("llm") or {}).get("input_tokens", 0)
                         + (d.get("llm") or {}).get("output_tokens", 0)
                         for d in records if d["run_id"] == r) for r in run_ids}
        kpi_cv: dict[str, list[float]] = defaultdict(list)
        for item in items:
            values = {r: next((s["telemetry"] for s in steps.get(r, [])
                               if (s["cell_id"], s["slice_id"], s["seq"]) == item), None)
                      for r in run_ids}
            for field in KPI_FIELDS:
                series = [v.get(field) for v in values.values() if v]
                cv = spread(series).get("cv")
                if cv is not None:
                    kpi_cv[field].append(cv)

        out[key] = {
            "runs": run_ids, "repeats": len(run_ids),
            "scenario": config.get("scenario"), "seed": config.get("seed"),
            "variant": config.get("variant"), "experiment": config.get("experiment"),
            "agreement": agreement,
            "executed_actions_jaccard": distribution(pairs),
            "faults_recovered_agree": (sum(recovered_agree) / len(recovered_agree)
                                       if recovered_agree else None),
            "time_to_mitigate_steps": {
                "/".join(map(str, k)): spread([f["time_to_mitigate"] for f in fs])
                for k, fs in by_fault.items()},
            "record_ms_mean": spread([sum(v) / len(v) if v else None
                                      for v in record_ms.values()]),
            "tokens_per_run": spread(list(tokens.values())),
            "kpi_cv_mean": {field: (sum(v) / len(v) if v else None)
                            for field, v in kpi_cv.items()},
        }
    return {"groups": out, "groups_with_repeats": len(out)}
