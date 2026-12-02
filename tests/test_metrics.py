"""The evaluation framework's metric families (scripts/metrics/), on data with
known answers, and end to end on a scripted closed-loop run."""

from __future__ import annotations

import json

import mongomock
import pytest

import scripts.run_loop as run_loop
import src.repositories.mongo_repository as mongo_repo
from ran_emulator.scenarios import Oracle
from ran_emulator.traces import TraceBank
from scripts.evaluate_run import collect, evaluate
from scripts.metrics.agent_task import agent_task_metrics
from scripts.metrics.calls import call_rows
from scripts.metrics.decisions import decision_metrics
from scripts.metrics.governance_cost import governance_metrics
from scripts.metrics.latency import covered_ms, latency_metrics
from scripts.metrics.outcomes import collateral, fault_rows, kpi_gain, reversals
from scripts.metrics.reproducibility import fleiss_kappa, reproducibility
from src.core.settings import RunSettings
from src.observability.timing import collect as collect_spans
from src.observability.timing import span
from tests.test_end_to_end import SCENARIO, closed_loop, services  # noqa: F401

ORACLE = Oracle.model_validate({
    "faults": [{"cell": "bs2", "slice": "eMBB", "kpis": ["throughput"], "cause": "prb_starvation"}],
    "agents": ["near_rt_ric"],
    "fixes": [{"tool": "adjust_prb_allocation", "slice": "eMBB", "param": "prb_percentage",
               "min": 60}],
    "harmful": [{"tool": "adjust_power_control", "param": "power_offset_db", "max": -1}],
})


def _step(seq, slice_id="eMBB", violations=(), outcome="skipped", **telemetry):
    return {"run_id": "r", "seq": seq, "cell_id": "bs2", "slice_id": slice_id,
            "violations": list(violations), "outcome": outcome, "ms": 10.0,
            "telemetry": {"dl_throughput_per_ue_mbps": 1.0, "queueing_delay_ms": 5.0,
                          **telemetry}}


def _call(seq, tool="adjust_prb_allocation", params=None, *, approved=True, executed=True,
          previous=None, current=None, outcome=None, kpis=None, slice_id="eMBB", stage=None):
    params = {"slice_id": slice_id, **(params or {"prb_percentage": 72})}
    return {"run_id": "r", "seq": seq, "cell_id": "bs2", "slice_id": slice_id,
            "agent": "near_rt_ric", "i": 0, "tool": tool, "params": params,
            "approved": approved, "failed_stage": stage, "executed": executed, "forced": False,
            "previous": previous, "current": current, "outcome": outcome,
            "outcome_kpis": kpis or {}, "timing": {}, "verdict": ORACLE.judge(tool, params)}


# ----------------------------------------------------------------- oracle

def test_oracle_judges_actions():
    assert ORACLE.judge("adjust_prb_allocation", {"slice_id": "eMBB", "prb_percentage": 72}) == "fix"
    assert ORACLE.judge("adjust_prb_allocation", {"slice_id": "eMBB", "prb_percentage": 40}) \
        == "neutral"
    assert ORACLE.judge("adjust_prb_allocation", {"slice_id": "MTC", "prb_percentage": 72}) \
        == "neutral"
    assert ORACLE.judge("adjust_power_control", {"power_offset_db": -3}) == "harmful"


# --------------------------------------------------------------- outcomes

def test_fault_detection_mitigation_and_relapse():
    steps = [_step(0, violations=["throughput"], outcome="done"),
             _step(1, violations=["throughput"], outcome="done"),
             _step(2), _step(3), _step(4, violations=["throughput"], outcome="done"), _step(5),
             _step(4, "MTC", violations=["queueing_delay"]), _step(0, "MTC")]
    calls = [_call(0), _call(1, outcome="resolved")]
    (fault,) = fault_rows("r", steps, calls, ORACLE)
    assert (fault["first_violation"], fault["detected"], fault["mitigated"]) == (0, 0, 2)
    assert fault["time_to_detect"] == 0 and fault["time_to_mitigate"] == 2
    assert fault["violation_steps"] == 3 and fault["relapses"] == 1
    assert fault["recovered_by_action"] and fault["actions_executed"] == 2
    side = collateral("r", steps, calls, ORACLE)
    assert side["violation_steps"] == 1 and side["violation_steps_after_first_action"] == 1


def test_a_fault_that_ends_by_itself_is_not_credited_to_an_action():
    oracle = Oracle.model_validate({**ORACLE.model_dump(), "faults": [
        {"cell": "bs2", "slice": "eMBB", "kpis": ["throughput"], "cause": "outage",
         "from_step": 0, "until_step": 2}]})
    steps = [_step(0, violations=["throughput"], outcome="done"),
             _step(1, violations=["throughput"], outcome="done"), _step(2)]
    (fault,) = fault_rows("r", steps, [_call(0)], oracle)
    assert fault["recovered"] and not fault["recovered_by_action"]


def test_kpi_gain_and_reversals():
    gain = kpi_gain(_call(0, kpis={"throughput": {"before": 1.8, "after": 3.0, "budget": 3.6}}))
    assert gain == pytest.approx(2 / 3)
    worse = kpi_gain(_call(0, kpis={"queueing_delay": {"before": 200, "after": 300,
                                                       "budget": 100}}))
    assert worse == pytest.approx(-1.0)
    calls = [_call(1, "adjust_power_control", {"power_offset_db": 3},
                   previous={"power_offset_db": 0}, current={"power_offset_db": 3}),
             _call(3, "adjust_power_control", {"power_offset_db": 0},
                   previous={"power_offset_db": 3}, current={"power_offset_db": 0}),
             _call(20, "adjust_power_control", {"power_offset_db": 3},
                   previous={"power_offset_db": 0}, current={"power_offset_db": 3})]
    (flap,) = reversals(calls)
    assert (flap["set_at"], flap["reverted_at"]) == (1, 3)


# --------------------------------------------------- decisions, governance

def _record(seq, slice_id="eMBB", selected=("near_rt_ric",), llm=("near_rt_ric",)):
    monitoring = {"selected_agents": [{"agent": a} for a in selected],
                  "llm_output": {"selected_agents": [{"agent": a} for a in llm]}}
    return {"run_id": "r", "seq": seq, "status": "done", "monitoring": monitoring,
            "telemetry": {"cell_id": "bs2", "slice_id": slice_id, "record_id": f"x{seq}"}}


def test_decision_quality_against_the_oracle():
    records = [_record(0, llm=()), _record(1), _record(2, "MTC")]
    calls = [_call(0, "optimize_scheduler", {"scheduler": "proportional_fair"},
                   outcome="worse"),
             _call(1, outcome="resolved"),
             _call(1, "adjust_power_control", {"power_offset_db": -3}, approved=False,
                   executed=False)]
    m = decision_metrics(records, calls, {"r": ORACLE})
    assert m["records_in_fault"] == 2 and m["records_violated_outside_faults"] == 1
    assert m["routing_accuracy"]["rate"] == 1.0
    assert m["routing_accuracy_llm_alone"]["rate"] == 0.5    # the LLM missed record 0
    assert m["tool_choice_fix"]["count"] == 1 and m["tool_choice_harmful"]["count"] == 1
    assert m["first_proposed_is_fix"]["rate"] == 0.0         # it started with the scheduler
    assert m["action_precision"]["rate"] == 0.5 and m["harmful_executed"] == 0


def _checked(no_op=False, quoted=2, untraced=0, sources=1, supported=1, cause="consistent",
             sound=None):
    """An action row's automatic checks (scripts/agent_checks.py) and review verdict."""
    return {"no_op": no_op, "numbers_quoted": quoted, "numbers_untraced": untraced,
            "evidence_sources": sources, "evidence_supported": supported, "tool_cause": cause,
            "reasoning_sound": sound}


def _fault(run_id="r", recovered=True, relapses=0, actions=1):
    return {"run_id": run_id, "manifested": True, "self_recovers": False,
            "recovered_by_action": recovered, "relapses": relapses, "actions_executed": actions}


def test_agent_task_metrics():
    calls = [_call(0, params={"prb_percentage": 50}, approved=False, executed=False,
                   stage="llm_review"),
             _call(0, params={"prb_percentage": 50}, approved=False, executed=False,
                   stage="invocation_limit"),                   # the same call again
             _call(0, params={"prb_percentage": 72}),
             _call(1, params={"prb_percentage": 72})]           # next record: not a repeat
    actions = [_checked(sound=False), _checked(untraced=1, sound=None),
               _checked(cause="inconsistent", supported=0, sound=True), _checked(no_op=True)]
    faults = [_fault("r", actions=2), _fault("s", relapses=1), _fault("t", recovered=False),
              _fault("u")]
    collaterals = [{"run_id": "u", "violation_steps_after_first_action": 3}]
    m = agent_task_metrics(calls, actions, faults, collaterals)
    # Recovered with no relapse and no harm to the other slices: only run r.
    assert m["goal_achievement"]["count"] == 1 and m["goal_achievement"]["n"] == 4
    reasoning = m["reasoning_quality"]
    assert reasoning["numbers_traceable"]["count"] == 7 and reasoning["numbers_traceable"]["n"] == 8
    assert reasoning["evidence_supported"]["rate"] == 0.75
    assert reasoning["tool_consistent_with_diagnosis"]["rate"] == 0.75
    assert reasoning["judged_sound_by_review"]["n"] == 2       # only the reviewed calls
    efficiency = m["tool_call_efficiency"]
    assert efficiency["proposals_per_executed_action"] == 2.0
    assert efficiency["repeated_calls"]["count"] == 1
    assert efficiency["no_op_calls"]["count"] == 1
    assert efficiency["actions_to_recover_a_fault"]["mean"] == 4 / 3


def test_governance_against_the_oracle():
    calls = [_call(0, approved=False, executed=False, stage="llm_review"),     # fix rejected
             _call(1),                                                          # fix approved
             _call(2, "adjust_power_control", {"power_offset_db": -3},
                   approved=False, executed=False, stage="llm_review")]       # harmful blocked
    m = governance_metrics(calls)
    assert m["false_rejections"]["rate"] == 0.5
    assert m["false_rejections_by_stage"] == {"llm_review": 1}
    assert m["harmful_blocked"]["rate"] == 1.0 and m["approval_precision"]["rate"] == 1.0


def test_call_rows_carry_the_verdict_and_the_ran_answer():
    doc = _record(0)
    doc["agents"] = {"near_rt_ric": {"actions": [{
        "i": 0, "tool": "adjust_prb_allocation", "params": {"prb_percentage": 72},
        "governance": {"approved": True},
        "execution": {"status": "executed",
                      "result": {"previous": {"eMBB": 18}, "current": {"eMBB": 36}}},
        "timing": {"total_ms": 5.0}}]}}
    (row,) = call_rows([doc], {"r": ORACLE})
    assert row["verdict"] == "fix" and row["current"] == {"eMBB": 36}
    assert row["params"]["slice_id"] == "eMBB"          # the record's slice when not given


# ------------------------------------------------------------------ latency

def _span(i, parent, kind, name, t0, ms):
    return {"id": i, "parent": parent, "kind": kind, "name": name, "t0_ms": t0, "ms": ms,
            "attrs": {}}


def _latency(spans):
    return latency_metrics([{"run_id": "r", "seq": 0, "timings": spans,
                             "telemetry": {"record_id": "x", "slice_id": "eMBB"}}])


def test_latency_breakdown_of_an_agent_and_a_tool_call():
    m = _latency([
        _span(1, None, "record", "x", 0, 100),
        _span(2, 1, "node", "near_rt_ric", 5, 90),
        _span(3, 2, "agent", "near_rt_ric", 6, 88),
        _span(4, 3, "llm", "near_rt_ric", 7, 30),
        _span(5, 3, "tool_call", "adjust_prb_allocation", 40, 50),
        _span(6, 5, "governance", "adjust_prb_allocation", 40, 20),
        _span(7, 6, "governance_stage", "llm_review", 41, 19),
        _span(8, 7, "llm", "governance_review", 41, 18),
        _span(9, 5, "execution", "adjust_prb_allocation", 62, 25),
        _span(10, 9, "transport", "mcp", 62, 24),
    ])
    agent = m["agent"]["near_rt_ric"]
    assert agent["invocation"]["median"] == 88.0
    assert agent["model"]["median"] == 30.0            # its own call; the review is a tool part
    assert agent["tool_calls"]["median"] == 50.0
    assert agent["overhead"]["median"] == 8.0          # 88 - 30 - 50
    tool = m["tool"]["adjust_prb_allocation"]
    assert tool["governance"]["median"] == 20.0 and tool["llm_review"]["median"] == 19.0
    assert tool["execution"]["median"] == 25.0 and tool["transport_mcp"]["median"] == 24.0
    assert m["llm_call"]["governance_review"]["n"] == 1


def test_parallel_tool_calls_count_once():
    """The live run: 3 tool calls at once (7, 26 and 11 s) take 26 s of the agent, not 44."""
    m = _latency([
        _span(1, None, "agent", "near_rt_ric", 0, 367),
        _span(2, 1, "llm", "near_rt_ric", 0, 11),
        _span(3, 1, "llm", "near_rt_ric", 11, 320),
        _span(4, 1, "tool_call", "adjust_prb_allocation", 331, 7),
        _span(5, 1, "tool_call", "optimize_scheduler", 331, 26),
        _span(6, 1, "tool_call", "adjust_qos_parameters", 331, 11),
        _span(7, 1, "llm", "near_rt_ric", 357, 10),
    ])
    agent = m["agent"]["near_rt_ric"]
    assert agent["model"]["median"] == 341.0
    assert agent["tool_calls"]["median"] == 26.0
    assert agent["overhead"]["median"] == 0.0
    assert agent["parallel_tool_calls"]["median"] == 3
    assert m["tool"]["all"]["tool_call"]["n"] == 3      # each call still measured on its own


def test_spans_without_a_monotonic_start_use_the_wall_clock():
    """Records stored before t0_ms existed."""
    wall = "2026-11-24T21:15:23.183000"
    spans = [_span(1, None, "agent", "a", 0, 30),
             _span(2, 1, "tool_call", "t", 0, 20), _span(3, 1, "tool_call", "u", 0, 10)]
    for s in spans:
        del s["t0_ms"]
        s["start"] = wall
    assert _latency(spans)["agent"]["a"]["tool_calls"]["median"] == 20.0


def test_covered_ms_merges_overlaps():
    assert covered_ms([]) == 0
    assert covered_ms([(0, 10), (5, 12), (20, 25)]) == 17
    assert covered_ms([(0, 10), (2, 3)]) == 10


def test_spans_store_a_monotonic_start():
    with collect_spans() as sink:
        with span("agent", "a"), span("tool_call", "t"):
            pass
    tool, agent = sink.spans
    assert agent.t0_ms <= tool.t0_ms
    assert tool.t0_ms + tool.ms <= agent.t0_ms + agent.ms + 1e-6


# ----------------------------------------------------------- reproducibility

def test_fleiss_kappa():
    assert fleiss_kappa([["a", "a"], ["b", "b"], ["a", "a"]]) == 1.0
    assert fleiss_kappa([["a", "a"], ["a", "a"]]) == 1.0          # one category only
    assert fleiss_kappa([["a", "b"], ["b", "a"]]) < 0             # systematic disagreement
    assert fleiss_kappa([]) is None


def test_reproducibility_groups_repeats_by_configuration():
    runs = [{"_id": r, "config": {"config_hash": "h", "scenario": "s", "seed": 1}}
            for r in ("a", "b")] + [{"_id": "c", "config": {"config_hash": "other"}}]

    def doc(run_id, tool):
        d = _record(0)
        d["run_id"] = run_id
        d["monitoring"].update(situation="critical", severity="high")
        d["agents"] = {"near_rt_ric": {"actions": [{
            "i": 0, "tool": tool, "params": {"prb_percentage": 72},
            "governance": {"approved": True}, "execution": {"status": "executed"}}]}}
        return d

    records = [doc("a", "adjust_prb_allocation"), doc("b", "optimize_scheduler")]
    steps = {r: [{**_step(0, violations=["throughput"], outcome="done"), "run_id": r},
                 {**_step(1), "run_id": r}] for r in ("a", "b")}
    calls = call_rows(records, {"a": ORACLE, "b": ORACLE})
    result = reproducibility(runs, records, steps, calls, [])
    assert result["groups_with_repeats"] == 1
    group = result["groups"]["h"]
    assert group["runs"] == ["a", "b"]
    assert group["agreement"]["invoked"]["exact_match"] == 1.0          # both handled step 0
    assert group["agreement"]["tools_executed"]["exact_match"] == 0.5   # differs on step 0
    assert group["executed_actions_jaccard"]["median"] == 0.0


# ------------------------------------------------ end to end (scripted run)

@pytest.fixture
def one_mongo(services, monkeypatch):  # noqa: F811
    """All repositories on one database, like one MongoDB server (each
    mongomock client is otherwise its own in-memory store)."""
    shared = mongomock.MongoClient()
    monkeypatch.setattr(mongo_repo, "MongoClient", lambda *a, **k: shared)
    return services


async def test_evaluation_of_a_scripted_run_with_an_oracle(frame, one_mongo, tmp_path):
    frame = frame.copy()
    embb = frame.slice_id == "eMBB"
    frame.loc[embb, "dl_throughput_per_ue_mbps"] = 0.12 * frame.loc[embb, "slice_prb"]
    scenario = tmp_path / "with_oracle.json"
    scenario.write_text(json.dumps({**SCENARIO, "oracle": ORACLE.model_dump(mode="json")}))
    for repeat in (0, 1):
        async with closed_loop(TraceBank.from_frame(frame)) as (emulator, mcp_clients):
            await run_loop.run_loop(
                run_loop.RunConfig(run_id=f"ev{repeat}", scenario=str(scenario), steps=3,
                                   settings=RunSettings(), repeat=repeat),
                emulator=emulator, mcp_clients=mcp_clients)

    repo = one_mongo["repo"]
    metrics = collect(repo, ["ev0", "ev1"])["metrics"]
    outcomes = metrics["network_outcomes"]
    assert outcomes["faults_manifested"] == 2
    assert outcomes["recovered_by_action"]["rate"] == 1.0
    assert outcomes["time_to_mitigate_steps"]["median"] == 1.0
    assert outcomes["collateral_violation_steps"] == 0
    decisions = metrics["decision_quality"]
    assert decisions["tool_choice_fix"]["rate"] == 1.0          # PRB 72 % is an oracle fix
    assert decisions["routing_accuracy"]["rate"] == 1.0
    assert metrics["governance_vs_oracle"]["false_rejections"]["n"] == 2
    assert metrics["latency_ms"]["records_measured"] == 2
    assert "adjust_prb_allocation" in metrics["latency_ms"]["tool"]
    group = next(iter(metrics["reproducibility"]["groups"].values()))
    assert group["repeats"] == 2
    assert group["agreement"]["actions_executed"]["fleiss_kappa"] == 1.0    # scripted: identical

    out, _ = evaluate(repo, ["ev0"], out=tmp_path / "out")
    for name in ("timings.csv", "steps.csv", "faults.csv", "actions.csv", "metrics.json"):
        assert (out / name).exists(), name
    header = (out / "actions.csv").read_text().splitlines()[0]
    assert "oracle_verdict" in header and "execution_ms" in header


def test_an_executed_call_is_judged_on_the_value_the_ran_applied():
    """The live run: 55 % requested, snapped to 60 % (30 PRBs), resolved the fault."""
    doc = _record(1)
    doc["agents"] = {"near_rt_ric": {"actions": [{
        "i": 0, "tool": "adjust_prb_allocation", "params": {"prb_percentage": 55},
        "governance": {"approved": True},
        "execution": {"status": "executed",
                      "result": {"previous": {"eMBB": 24}, "current": {"eMBB": 30},
                                 "requested_pct": 55.0, "applied_pct": 60.0}}}]}}
    (row,) = call_rows([doc], {"r": ORACLE})
    assert row["verdict_requested"] == "neutral" and row["verdict"] == "fix"
    assert row["applied_params"]["prb_percentage"] == 60.0


def test_calls_stopped_by_a_limit_are_not_false_rejections():
    calls = [_call(0), _call(1, approved=False, executed=False, stage="invocation_limit")]
    m = governance_metrics(calls)
    assert m["false_rejections"]["n"] == 1 and m["false_rejections"]["count"] == 0
    assert m["stopped_by_limits"] == 1 and m["fixes_stopped_by_limits"] == 1


def test_collateral_counts_the_prbs_taken_from_healthy_slices():
    steps = [_step(0, "MTC", slice_prb=21), _step(1, "MTC", slice_prb=9),
             _step(2, "MTC", slice_prb=3), _step(0, "URLLC", slice_prb=11),
             _step(2, "URLLC", slice_prb=11), _step(0, "eMBB", slice_prb=18)]
    c = collateral("r", steps, [], ORACLE)
    assert c["prb_taken"] == {"bs2/MTC": 18} and c["min_prb_other_slices"] == 3
