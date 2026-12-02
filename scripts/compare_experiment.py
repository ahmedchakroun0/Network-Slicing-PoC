"""Compare the variants of an experiment, or every experiment of a campaign:
the paper's tables and figure data.

    poetry run python scripts/compare_experiment.py results/<experiment>/manifest.json
    poetry run python scripts/compare_experiment.py results/<experiment>/manifest.json --by scenario
    poetry run python scripts/compare_experiment.py --campaign results/<campaign>

Reads the manifest written by scripts/run_experiment.py, groups the finished
runs (by variant by default; or by scenario, or variant+scenario), evaluates
each group with scripts/evaluate_run.collect and writes, next to the manifest
(for a campaign: each experiment's folder, and summary/ with every
experiment/variant side by side, plus runs.csv listing every run):

    comparison.json         every metric of every group, plus reproducibility
    comparison.csv          the headline metrics, one row per metric, one column per group
    table_<family>.tex      one LaTeX table per family (setup, latency, outcomes,
                            agent, governance_cost, reproducibility)
    latency_samples.csv     every span (group, kind, name, agent, ms): latency CDFs
    kpi_series.csv          the KPI series of every run: KPI-over-time figures
    faults.csv              every oracle fault of every run

Only finished runs are compared. A run stopped by the model provider, or that
failed, would bias its group: it is left out and listed in comparison.json
("excluded") and in the printed summary; resume the experiment to rerun it.
The "setup" rows show how many runs each group has and which models actually
answered: a group served by fallback models is not comparable with one
served by the configured model.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd

from scripts.evaluate_run import _step_rows, collect
from src.repositories.mongo_repository import MongoRepository

USABLE = {"finished", "finished (resumed)"}


def _get(data: Any, path: str) -> Any:
    for key in path.split("."):
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def _rate(value: Any) -> str:
    if not isinstance(value, dict) or value.get("rate") is None:
        return "--"
    return f"{100 * value['rate']:.0f}\\% ({value['count']}/{value['n']})"


def _num(digits: int = 0, scale: float = 1.0) -> Callable[[Any], str]:
    def fmt(value: Any) -> str:
        return "--" if value is None else f"{value / scale:.{digits}f}"
    return fmt


def _kappa_mean(dimension: str) -> Callable[[dict[str, Any]], Any]:
    def get(metrics: dict[str, Any]) -> Any:
        values = [g["agreement"][dimension]["fleiss_kappa"]
                  for g in metrics["reproducibility"]["groups"].values()
                  if g["agreement"][dimension]["fleiss_kappa"] is not None]
        return sum(values) / len(values) if values else None
    return get


def _cv_mean(path: str) -> Callable[[dict[str, Any]], Any]:
    def get(metrics: dict[str, Any]) -> Any:
        values = [_get(g, path) for g in metrics["reproducibility"]["groups"].values()]
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else None
    return get


def _served(metrics: dict[str, Any]) -> str:
    """The models that answered, with their share of the calls."""
    served = metrics.get("models_served") or {}
    total = sum(served.values())
    if not total:
        return "--"
    return "; ".join(f"{name.removeprefix('litellm_proxy/')} {100 * n / total:.0f}\\%"
                     for name, n in sorted(served.items(), key=lambda kv: -kv[1]))


def _blank(_: Any) -> str:
    """A heading row: the metrics under it carry the values."""
    return ""


# Table captions; a family's key names its file (table_<family>.tex).
FAMILY_TITLES = {
    "setup": "Setup",
    "latency": "Latency",
    "outcomes": "Network outcomes",
    "agent": "Agent intelligence and task execution",
    "governance_cost": "Governance and cost",
    "reproducibility": "Reproducibility",
}

# (family, label, getter: path in metrics, function or None for a heading, formatter)
HEADLINES: list[tuple[str, str, Any, Callable[[Any], str]]] = [
    ("setup", "Runs compared", lambda m: len(m.get("run_ids") or []), _num(0)),
    ("setup", "Models that answered (share of calls)", _served, str),
    ("latency", "Record end to end, median (s)", "latency_ms.record.median", _num(1, 1000)),
    ("latency", "Record end to end, p95 (s)", "latency_ms.record.p95", _num(1, 1000)),
    ("latency", "Monitoring decision, median (s)", "latency_ms.node.monitoring.median",
     _num(1, 1000)),
    ("latency", "Near-RT RIC invocation, median (s)",
     "latency_ms.agent.near_rt_ric.invocation.median", _num(1, 1000)),
    ("latency", "  of which model time, median (s)",
     "latency_ms.agent.near_rt_ric.model.median", _num(1, 1000)),
    ("latency", "Non-RT RIC invocation, median (s)",
     "latency_ms.agent.non_rt_ric.invocation.median", _num(1, 1000)),
    ("latency", "Tool call, median (ms)", "latency_ms.tool.all.tool_call.median", _num(0)),
    ("latency", "  governance, median (ms)", "latency_ms.tool.all.governance.median", _num(0)),
    ("latency", "  of which LLM review, median (ms)", "latency_ms.tool.all.llm_review.median",
     _num(0)),
    ("latency", "  execution on the RAN, median (ms)", "latency_ms.tool.all.execution.median",
     _num(0)),
    ("latency", "  MCP hop, median (ms)", "latency_ms.tool.all.transport_mcp.median", _num(1)),
    ("outcomes", "Faults recovered (any cause)", "network_outcomes.recovered", _rate),
    ("outcomes", "Time to detect, median (steps)", "network_outcomes.time_to_detect_steps.median",
     _num(1)),
    ("outcomes", "Time to mitigate, median (steps)",
     "network_outcomes.time_to_mitigate_steps.median", _num(1)),
    ("outcomes", "Violated steps per fault, mean",
     "network_outcomes.violation_steps_per_fault.mean", _num(1)),
    ("outcomes", "Relapses after recovery", "network_outcomes.relapses", _num(0)),
    ("outcomes", "Collateral violated steps (other slices)",
     "network_outcomes.collateral_violation_steps", _num(0)),
    ("outcomes", "PRBs taken from other slices (max per run, summed)",
     "network_outcomes.collateral_prb_taken", _num(0)),
    ("outcomes", "Fewest PRBs left to another slice", "network_outcomes.collateral_min_prb",
     _num(0)),
    ("outcomes", "KPI gap closed per action, median", "network_outcomes.kpi_gain.all.median",
     _num(2)),
    ("outcomes", "Controls reverted within 5 steps", "network_outcomes.reversals.count", _num(0)),
    # Agent intelligence and task execution: task success, goal achievement,
    # planning, reasoning, tool selection and tool call efficiency.
    ("agent", "Task success rate (faults recovered by an action)",
     "network_outcomes.recovered_by_action", _rate),
    ("agent", "Goal achievement (SLA restored and held, no collateral)",
     "agent_task.goal_achievement", _rate),
    ("agent", "Action success (executed calls that improved the KPIs)",
     "decision_quality.action_precision", _rate),
    ("agent", "Planning accuracy (right agents invoked)", "decision_quality.routing_accuracy",
     _rate),
    ("agent", "  by the Monitoring LLM alone", "decision_quality.routing_accuracy_llm_alone",
     _rate),
    ("agent", "Reasoning quality", None, _blank),
    ("agent", "  numbers in the rationale traceable",
     "agent_task.reasoning_quality.numbers_traceable", _rate),
    ("agent", "  evidence sources supported", "agent_task.reasoning_quality.evidence_supported",
     _rate),
    ("agent", "  tool consistent with the diagnosis",
     "agent_task.reasoning_quality.tool_consistent_with_diagnosis", _rate),
    ("agent", "  judged sound by the governance review",
     "agent_task.reasoning_quality.judged_sound_by_review", _rate),
    ("agent", "Tool selection accuracy", None, _blank),
    ("agent", "  proposed calls that are a fix", "decision_quality.tool_choice_fix", _rate),
    ("agent", "  first executed call is a fix", "decision_quality.first_executed_is_fix", _rate),
    ("agent", "  proposed calls that are harmful", "decision_quality.tool_choice_harmful", _rate),
    ("agent", "Tool call efficiency", None, _blank),
    ("agent", "  calls proposed per executed action",
     "agent_task.tool_call_efficiency.proposals_per_executed_action", _num(1)),
    ("agent", "  actions executed to recover a fault, mean",
     "agent_task.tool_call_efficiency.actions_to_recover_a_fault.mean", _num(1)),
    ("agent", "  repeated calls (same call again in one invocation)",
     "agent_task.tool_call_efficiency.repeated_calls", _rate),
    ("agent", "  no-op calls (value already in force)",
     "agent_task.tool_call_efficiency.no_op_calls", _rate),
    ("agent", "Harmful calls executed", "decision_quality.harmful_executed", _num(0)),
    ("agent", "Unnecessary calls executed", "decision_quality.unnecessary_executed", _num(0)),
    ("governance_cost", "Calls approved", "governance.approved", _rate),
    ("governance_cost", "Harmful calls blocked", "governance_vs_oracle.harmful_blocked", _rate),
    ("governance_cost", "Fixes rejected (false rejections)",
     "governance_vs_oracle.false_rejections", _rate),
    ("governance_cost", "Approved calls not harmful", "governance_vs_oracle.approval_precision",
     _rate),
    ("governance_cost", "Calls forced by the middleware", "governance_vs_oracle.forced_calls",
     _rate),
    ("governance_cost", "Model calls per processed record, mean", "cost.per_record.calls.mean",
     _num(1)),
    ("governance_cost", "Tokens per processed record, mean (k)",
     lambda m: _sum_means(m, ("input_tokens", "output_tokens")), _num(1, 1000)),
    ("governance_cost", "Tokens per fault recovered (k)", "cost.tokens_per_recovered_fault",
     _num(1, 1000)),
    ("governance_cost", "Estimated cost (USD)", "cost.estimated_usd.total", _num(3)),
    ("reproducibility", "Repeat groups", "reproducibility.groups_with_repeats", _num(0)),
    ("reproducibility", "Agents invoked, Fleiss kappa", _kappa_mean("agents"), _num(2)),
    ("reproducibility", "Tools executed, Fleiss kappa", _kappa_mean("tools_executed"), _num(2)),
    ("reproducibility", "Executed parameters, Fleiss kappa", _kappa_mean("actions_executed"),
     _num(2)),
    ("reproducibility", "Governance outcome, Fleiss kappa", _kappa_mean("governance"), _num(2)),
    ("reproducibility", "Executed actions, Jaccard (median)",
     _cv_mean("executed_actions_jaccard.median"), _num(2)),
    ("reproducibility", "Record latency, CV", _cv_mean("record_ms_mean.cv"), _num(2)),
    ("reproducibility", "Tokens per run, CV", _cv_mean("tokens_per_run.cv"), _num(2)),
]


def _sum_means(metrics: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    values = [_get(metrics, f"cost.per_record.{k}.mean") for k in keys]
    return None if any(v is None for v in values) else sum(values)


def headline_rows(results: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    rows = []
    for family, label, getter, fmt in HEADLINES:
        row = {"family": family, "metric": label}
        for group, metrics in results.items():
            value = (None if getter is None else
                     getter(metrics) if callable(getter) else _get(metrics, getter))
            row[group] = fmt(value)
        rows.append(row)
    return rows


def latex(rows: list[dict[str, str]], groups: list[str], family: str, experiment: str) -> str:
    head = " & ".join(["Metric", *(g.replace("_", "\\_") for g in groups)])
    body = "\n".join(
        " & ".join([r["metric"].replace("  ", "\\quad "), *(r[g] for g in groups)]) + r" \\"
        for r in rows if r["family"] == family)
    title = FAMILY_TITLES.get(family, family.replace("_", " ").capitalize())
    caption = f"{title}: {experiment.replace('_', ' ')}"
    return "\n".join([
        r"\begin{table}[t]", r"\centering", f"\\caption{{{caption}}}",
        f"\\label{{tab:{experiment}-{family}}}",
        r"\begin{tabular}{l" + "r" * len(groups) + "}", r"\toprule", head + r" \\", r"\midrule",
        body, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def _group_key(cell: dict[str, Any], by: str) -> str:
    if by == "variant":
        return cell["variant"]
    if by == "scenario":
        return Path(cell["scenario"]).stem
    return f"{cell['variant']}/{Path(cell['scenario']).stem}"


def _split(cells: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(finished runs, the others: stopped, failed, never run)."""
    usable = [c for c in cells if c.get("status") in USABLE]
    return usable, [c for c in cells if c.get("status") not in USABLE]


def _excluded(cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: c.get(k) for k in ("run_id", "status", "stop_reason", "error")}
            for c in cells]


def compare(manifest_path: Path, *, by: str = "variant",
            repository: MongoRepository | None = None, out: Path | None = None) -> Path:
    repository = repository or MongoRepository()
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    experiment = manifest["experiment"]["name"]
    usable, excluded = _split(manifest["runs"])
    if not usable:
        raise ValueError(f"{experiment}: no finished run in the manifest")
    groups: dict[str, list[dict[str, Any]]] = {}
    for cell in usable:
        groups.setdefault(_group_key(cell, by), []).append(cell)
    return _write_comparison(groups, out or Path(manifest_path).parent, experiment,
                             {"experiment": manifest["experiment"], "by": by},
                             excluded, repository)


def compare_campaign(campaign_dir: Path, *, by: str = "variant",
                     repository: MongoRepository | None = None) -> Path:
    """Compare each experiment of a campaign, then all of them side by side
    (one group per experiment/variant) in <campaign>/summary/."""
    repository = repository or MongoRepository()
    campaign_dir = Path(campaign_dir)
    index = json.loads((campaign_dir / "campaign.json").read_text(encoding="utf-8"))
    groups: dict[str, list[dict[str, Any]]] = {}
    excluded: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    for entry in index["experiments"]:
        manifest_path = campaign_dir / entry["manifest"]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        usable, left_out = _split(manifest["runs"])
        if usable:
            compare(manifest_path, by=by, repository=repository)
        for cell in usable:
            groups.setdefault(f"{entry['name']}/{_group_key(cell, by)}", []).append(cell)
        excluded += left_out
        runs += [_run_row(entry["name"], cell, repository) for cell in manifest["runs"]]
    if not groups:
        raise ValueError(f"{campaign_dir}: no finished run in the campaign")
    out = campaign_dir / "summary"
    _write_comparison(groups, out, index["campaign"], {"campaign": index, "by": by},
                      excluded, repository)
    pd.DataFrame(runs).to_csv(out / "runs.csv", index=False)
    return out


def _run_row(experiment: str, cell: dict[str, Any], repository: MongoRepository
             ) -> dict[str, Any]:
    """One run of a campaign: where it belongs, its status and its size."""
    run = repository.runs.find_one({"_id": cell["run_id"]}, {"summary": 1, "status": 1}) or {}
    summary = run.get("summary") or {}
    llm = summary.get("llm") or {}
    return {"experiment": experiment, "run_id": cell["run_id"], "variant": cell["variant"],
            "scenario": Path(cell["scenario"]).stem, "seed": cell["seed"],
            "repeat": cell["repeat"], "status": cell.get("status"),
            "stop_reason": cell.get("stop_reason"), "error": cell.get("error"),
            "records_processed": summary.get("rows_processed"),
            "model_calls": llm.get("calls"), "input_tokens": llm.get("input_tokens"),
            "output_tokens": llm.get("output_tokens"),
            "started_at": cell.get("started_at"), "finished_at": cell.get("finished_at")}


def _write_comparison(groups: dict[str, list[dict[str, Any]]], out: Path, title: str,
                      header: dict[str, Any], excluded: list[dict[str, Any]],
                      repository: MongoRepository) -> Path:
    results, spans, steps, faults = {}, [], [], []
    for group, members in groups.items():
        found = collect(repository, [c["run_id"] for c in members])
        results[group] = found["metrics"]
        meta = {c["run_id"]: c for c in members}
        spans += [{"group": group, **{k: v for k, v in s.items() if k != "attrs"}}
                  for s in found["spans"]]
        for row in _step_rows(found["steps"]):
            cell = meta[row["run_id"]]
            steps.append({"group": group, "variant": cell["variant"],
                          "scenario": Path(cell["scenario"]).stem, "seed": cell["seed"],
                          "repeat": cell["repeat"], **row})
        faults += [{"group": group, **f} for f in found["faults"]]

    rows = headline_rows(results)
    names = list(results)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(
        json.dumps({**header, "groups": results, "excluded": _excluded(excluded)},
                   indent=2, default=float), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "comparison.csv", index=False)
    for family in dict.fromkeys(r["family"] for r in rows):
        (out / f"table_{family}.tex").write_text(latex(rows, names, family, title),
                                                 encoding="utf-8")
    pd.DataFrame(spans).to_csv(out / "latency_samples.csv", index=False)
    pd.DataFrame(steps).to_csv(out / "kpi_series.csv", index=False)
    pd.DataFrame(faults).to_csv(out / "faults.csv", index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path, nargs="?",
                        help="An experiment's manifest.json.")
    parser.add_argument("--campaign", type=Path, default=None,
                        help="A campaign folder (results/<campaign>/): compare all its "
                             "experiments.")
    parser.add_argument("--by", choices=["variant", "scenario", "variant+scenario"],
                        default="variant")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if (args.manifest is None) == (args.campaign is None):
        parser.error("give a manifest or --campaign, not both")
    if args.campaign is not None:
        out = compare_campaign(args.campaign, by=args.by)
    else:
        out = compare(args.manifest, by=args.by, out=args.out)
    print(pd.read_csv(out / "comparison.csv", keep_default_na=False).to_string(index=False))
    excluded = json.loads((out / "comparison.json").read_text(encoding="utf-8"))["excluded"]
    if excluded:
        print(f"\n{len(excluded)} run(s) left out (not finished):")
        for run in excluded:
            print(f"  {run['run_id']}: {run['status']} "
                  f"{run.get('stop_reason') or run.get('error') or ''}")
    print(f"\nWritten to {out}/")


if __name__ == "__main__":
    main()
