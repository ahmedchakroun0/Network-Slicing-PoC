"""Experiments (scripts/run_experiment.py, scripts/compare_experiment.py) and logging."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import pytest

from ran_emulator.traces import TraceBank
from scripts.compare_experiment import compare, compare_campaign
from scripts.run_experiment import ExperimentSpec, load_spec, run_experiment
from src.observability.logging import configure_logging, log_context
from src.repositories.mongo_repository import MongoRepository
from tests.test_end_to_end import SCENARIO, closed_loop, services  # noqa: F401
from tests.test_metrics import ORACLE, one_mongo  # noqa: F401

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def test_shipped_specs_are_valid():
    specs = sorted(EXPERIMENTS.glob("*.yaml"))
    assert specs
    for path in specs:
        spec = load_spec(path)
        assert len(spec.cells()) == (len(spec.variants) * len(spec.scenarios) * len(spec.seeds)
                                     * spec.repeats)


def test_the_matrix_and_its_run_ids():
    spec = ExperimentSpec(name="e", scenarios=["a", "b"], seeds=[1, None], repeats=2,
                          variants={"full": {}, "off": {"working_memory": False}})
    cells = spec.cells()
    assert len(cells) == 2 * 2 * 2 * 2
    assert cells[0]["run_id"] == "e/full/a/s1/r0"
    assert "e/off/b/sdefault/r1" in {c["run_id"] for c in cells}
    assert spec.settings("off").working_memory is False
    with pytest.raises(ValueError):
        ExperimentSpec(name="bad name!", scenarios=["a"])
    with pytest.raises(ValueError):
        ExperimentSpec(name="e", scenarios=["a"], variants={"x": {"bogus": 1}}).settings("x")


async def test_an_experiment_runs_resumes_and_compares(frame, one_mongo, tmp_path):  # noqa: F811
    frame = frame.copy()
    embb = frame.slice_id == "eMBB"
    frame.loc[embb, "dl_throughput_per_ue_mbps"] = 0.12 * frame.loc[embb, "slice_prb"]
    scenario = tmp_path / "with_oracle.json"
    scenario.write_text(json.dumps({**SCENARIO, "oracle": ORACLE.model_dump(mode="json")}))
    spec = ExperimentSpec(name="exp", scenarios=[str(scenario)], repeats=2, steps=3,
                          variants={"full": {}, "no_review": {"governance_llm_review": False}})
    repository = MongoRepository()
    async with closed_loop(TraceBank.from_frame(frame)) as (emulator, mcp_clients):
        manifest = await run_experiment(spec, results_dir=tmp_path / "results",
                                        emulator=emulator, mcp_clients=mcp_clients,
                                        repository=repository)
        runs = json.loads(manifest.read_text())["runs"]
        assert [r["status"] for r in runs] == ["finished"] * 4
        # Resume: nothing is run again.
        again = await run_experiment(spec, results_dir=tmp_path / "results",
                                     emulator=emulator, mcp_clients=mcp_clients,
                                     repository=repository)
    assert {r["status"] for r in json.loads(again.read_text())["runs"]} == {"finished (resumed)"}
    config = repository.runs.find_one({"_id": "exp/no_review/with_oracle/sdefault/r1"})["config"]
    assert config["variant"] == "no_review" and config["repeat"] == 1
    assert config["settings"]["governance_llm_review"] is False

    out = compare(manifest, repository=repository)
    table = pd.read_csv(out / "comparison.csv")
    assert list(table.columns) == ["family", "metric", "full", "no_review"]
    recovered = table[table.metric == "Task success rate (faults recovered by an action)"]
    assert recovered.iloc[0]["full"].startswith("100")
    groups = table[table.metric == "Repeat groups"]
    assert groups.iloc[0]["full"] == "1" and groups.iloc[0]["no_review"] == "1"
    for family in ("latency", "outcomes", "agent", "governance_cost", "reproducibility"):
        assert "\\begin{tabular}" in (out / f"table_{family}.tex").read_text()
    samples = pd.read_csv(out / "latency_samples.csv")
    assert {"full", "no_review"} == set(samples.group) and "tool_call" in set(samples.kind)
    series = pd.read_csv(out / "kpi_series.csv")
    assert len(series) == 2 * 2 * 3 * 3            # variants x repeats x steps x slices
    comparison = json.loads((out / "comparison.json").read_text())
    # The review stage ran only in the full gate.
    assert "llm_review" in comparison["groups"]["full"]["latency_ms"]["governance_stage"]
    assert "llm_review" not in comparison["groups"]["no_review"]["latency_ms"]["governance_stage"]


def test_logging_carries_the_context_into_json_lines(tmp_path):
    path = configure_logging("test", "INFO", json_file=tmp_path / "test.jsonl")
    try:
        with log_context(run_id="r1", variant="full"), log_context(agent="near_rt_ric",
                                                                  tool=None):
            logging.getLogger("x").info("hello %s", "world")
        logging.getLogger("x").debug("not at INFO")
    finally:
        configure_logging("test", "WARNING")            # drop the file handler
    (event,) = [json.loads(line) for line in path.read_text().splitlines()]
    assert event["message"] == "hello world" and event["service"] == "test"
    assert (event["run_id"], event["variant"], event["agent"]) == ("r1", "full", "near_rt_ric")
    assert "tool" not in event


def test_a_spec_whose_runs_stop_before_the_fault_is_refused(tmp_path):
    spec = ExperimentSpec(name="e", scenarios=["cell_interference"], steps=30)
    assert spec.unreachable_faults()          # its fault starts at step 30
    path = tmp_path / "e.yaml"
    path.write_text("name: e\nscenarios: [cell_interference]\nsteps: 30\n")
    with pytest.raises(ValueError, match="never see the fault"):
        load_spec(path)
    assert not ExperimentSpec(name="e", scenarios=["cell_interference"],
                              steps=60).unreachable_faults()


async def test_a_campaign_groups_experiments_and_leaves_out_unfinished_runs(
        frame, one_mongo, tmp_path):  # noqa: F811
    frame = frame.copy()
    embb = frame.slice_id == "eMBB"
    frame.loc[embb, "dl_throughput_per_ue_mbps"] = 0.12 * frame.loc[embb, "slice_prb"]
    scenario = tmp_path / "with_oracle.json"
    scenario.write_text(json.dumps({**SCENARIO, "oracle": ORACLE.model_dump(mode="json")}))
    first = ExperimentSpec(name="first", scenarios=[str(scenario)], steps=2,
                           variants={"full": {}, "no_review": {"governance_llm_review": False}})
    second = ExperimentSpec(name="second", scenarios=[str(scenario)], steps=2)
    repository = MongoRepository()
    results = tmp_path / "results"
    async with closed_loop(TraceBank.from_frame(frame)) as (emulator, mcp_clients):
        for spec in (first, second):
            await run_experiment(spec, results_dir=results, campaign="paper",
                                 emulator=emulator, mcp_clients=mcp_clients,
                                 repository=repository)

    campaign = results / "paper"
    index = json.loads((campaign / "campaign.json").read_text())
    assert [e["name"] for e in index["experiments"]] == ["first", "second"]
    assert repository.runs.find_one({"_id": "paper/first/full/with_oracle/sdefault/r0"})

    # A run stopped by the provider must not count in its group.
    manifest_path = campaign / "first" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["runs"][1]["status"] = "stopped"
    manifest["runs"][1]["stop_reason"] = "RateLimitError"
    manifest_path.write_text(json.dumps(manifest))

    out = compare_campaign(campaign, repository=repository)
    table = pd.read_csv(out / "comparison.csv")
    assert list(table.columns) == ["family", "metric", "first/full", "second/default"]
    runs = table[table.metric == "Runs compared"].iloc[0]
    assert runs["first/full"] == "1" and runs["second/default"] == "1"
    served = table[table.metric == "Models that answered (share of calls)"].iloc[0]
    assert served["first/full"] != "--"
    summary = json.loads((out / "comparison.json").read_text())
    assert [r["run_id"] for r in summary["excluded"]] == [
        "paper/first/no_review/with_oracle/sdefault/r0"]
    listed = pd.read_csv(out / "runs.csv")
    assert len(listed) == 3 and set(listed.status) == {"finished", "stopped"}
    assert (campaign / "first" / "comparison.csv").exists()     # each experiment too


async def test_an_experiment_halts_when_the_provider_is_rate_limited(
        one_mongo, tmp_path, monkeypatch):  # noqa: F811
    """After a run stopped by the provider, the next runs would stop at their
    first record: the experiment halts, and on resume reruns what is missing,
    including a run marked finished that did not reach its last step."""
    repository = MongoRepository()
    started = []
    limit = {"active": True}            # the provider's limit, reset before the resume

    async def fake_run_loop(config, **kwargs):
        started.append(config.run_id)
        repository.start_run(run_id=config.run_id, config={}, summary={"steps": config.steps})
        stopped = "RateLimitError" if limit["active"] and len(started) == 2 else None
        repository.finish_run(run_id=config.run_id, stopped=stopped)

    monkeypatch.setattr("scripts.run_loop.run_loop", fake_run_loop)
    spec = ExperimentSpec(name="e", scenarios=["baseline_bs2"], seeds=[1, 2, 3, 4], steps=5)
    manifest_path = await run_experiment(spec, results_dir=tmp_path, repository=repository)
    manifest = json.loads(manifest_path.read_text())
    assert manifest["halted"] == "RateLimitError"
    assert [c.get("status") for c in manifest["runs"]] == ["finished", "stopped", None, None]

    # A run closed as finished after 1 of its 5 steps (older code) is not done.
    repository.runs.update_one({"_id": "e/default/baseline_bs2/s1/r0"},
                               {"$set": {"summary.steps": 1}})
    started.clear()
    limit["active"] = False
    await run_experiment(spec, results_dir=tmp_path, repository=repository)
    assert started == ["e/default/baseline_bs2/s1/r0", "e/default/baseline_bs2/s2/r0",
                       "e/default/baseline_bs2/s3/r0", "e/default/baseline_bs2/s4/r0"]
