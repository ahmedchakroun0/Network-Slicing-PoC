"""The rule-based RIC controller (classical baseline, agents/heuristic_ric.py):
the pure decision rules, and one closed-loop run that drives it through the
real governance, tools, audit and verification, exactly like the LLM path."""

from __future__ import annotations

import json

import scripts.run_loop as run_loop
from agents.heuristic_ric import decide_action
from ran_emulator.traces import TraceBank
from src.core.settings import RunSettings
from tests.test_end_to_end import closed_loop, services  # noqa: F401 (fixtures)


def _invocation(agent: str, *, share: float, util: float, spare: float,
                violations=("throughput",), controls=None, cqi=None,
                slice_id="eMBB") -> dict:
    kpis = {
        "throughput": {"measured": 2.7, "budget": 3.6, "unit": "Mbps", "bound": "min"},
        "queueing_delay": {"measured": 300.0, "budget": 100.0, "unit": "ms", "bound": "max"},
    }
    state = {"slice_prb_share_pct": share, "prb_utilisation": util,
             "cell_prb": 100.0, "cell_spare_prb": spare}
    if cqi is not None:
        state["dl_cqi"] = cqi
    return {
        "agent": agent,
        "context": {
            "target": "bs2", "slice_id": slice_id,
            "sla_analysis": {"violations": list(violations), "kpis": kpis},
            "slice_state": state,
            "active_controls": controls or {},
        },
    }


def test_near_rt_raises_prb_on_a_throughput_violation():
    tool, args = decide_action(_invocation("near_rt_ric", share=36.0, util=1.0, spare=30.0))
    assert tool == "adjust_prb_allocation"
    assert 36 < args["prb_percentage"] <= 90           # raised, within the envelope
    assert args["target"] == "bs2" and args["slice_id"] == "eMBB"
    assert args["rationale"] and args["expected_effect"] and args["confidence"] == 1.0


def test_near_rt_respects_the_spare_prbs_of_the_cell():
    tool, args = decide_action(_invocation("near_rt_ric", share=36.0, util=1.0, spare=10.0))
    assert tool == "adjust_prb_allocation"
    assert args["prb_percentage"] <= 36 + 10 + 1       # cannot exceed the spare


def test_near_rt_falls_back_to_qos_when_no_prbs_are_free():
    tool, args = decide_action(_invocation("near_rt_ric", share=60.0, util=1.0, spare=0.0))
    assert tool == "adjust_qos_parameters"
    assert args["priority_level"] == 3                 # served first, borrows idle PRBs


# General rules: the cause is diagnosed from the telemetry (CQI, utilisation,
# which KPI is violated), never from the scenario.

def test_delay_only_on_a_good_link_raises_priority_not_prbs():
    # A demand burst: throughput budget met, queue grows. More PRBs would move
    # the cell to another split; scheduling priority is the contention lever.
    tool, args = decide_action(_invocation(
        "near_rt_ric", share=36.0, util=1.0, spare=12.0, cqi=8.0,
        violations=("queueing_delay",)))
    assert tool == "adjust_qos_parameters" and args["priority_level"] == 3


def test_degraded_link_with_delay_only_makes_the_link_robust():
    # Retransmissions on a degraded link (not PRB-saturated): back the MCS off.
    tool, args = decide_action(_invocation(
        "near_rt_ric", share=22.0, util=0.65, spare=4.0, cqi=4.5,
        violations=("queueing_delay",), slice_id="URLLC"))
    assert tool == "adjust_link_adaptation"
    assert args["mcs_offset"] <= -2 and args["target_bler"] <= 0.02
    assert args["slice_id"] == "URLLC"


def test_degraded_link_with_lost_throughput_raises_power():
    # Interference or coverage loss: a cell-wide power boost.
    tool, args = decide_action(_invocation(
        "near_rt_ric", share=36.0, util=1.0, spare=10.0, cqi=5.0,
        violations=("throughput", "queueing_delay")))
    assert tool == "adjust_power_control" and args["power_offset_db"] == 6.0
    assert "slice_id" not in args                       # cell-wide control


def test_degraded_link_on_a_saturated_slice_raises_power():
    tool, _ = decide_action(_invocation(
        "near_rt_ric", share=22.0, util=1.0, spare=0.0, cqi=1.0,
        violations=("queueing_delay",), slice_id="URLLC"))
    assert tool == "adjust_power_control"


def test_non_rt_holds_on_a_radio_problem():
    tool, args = decide_action(_invocation(
        "non_rt_ric", share=36.0, util=1.0, spare=10.0, cqi=5.0))
    assert tool is None and "radio" in args["reason"]


def test_near_rt_holds_when_its_control_is_already_in_force():
    tool, _ = decide_action(_invocation(
        "near_rt_ric", share=22.0, util=0.65, spare=4.0, cqi=4.5,
        violations=("queueing_delay",),
        controls={"mcs_offset": -2, "target_bler": 0.01}))
    assert tool is None
    tool, _ = decide_action(_invocation(
        "near_rt_ric", share=36.0, util=1.0, spare=10.0, cqi=5.0,
        controls={"power_offset_db": 6.0}))
    assert tool is None
    tool, _ = decide_action(_invocation(
        "near_rt_ric", share=60.0, util=1.0, spare=0.0, controls={"priority_level": 3}))
    assert tool is None


def test_non_rt_holds_when_the_same_policy_is_in_force():
    tool, args = decide_action(_invocation("non_rt_ric", share=40.0, util=1.0, spare=30.0))
    low, high = args["min_prb_ratio_pct"], args["max_prb_ratio_pct"]
    tool, _ = decide_action(_invocation(
        "non_rt_ric", share=40.0, util=1.0, spare=30.0,
        controls={"policy_min": low, "policy_max": high}))
    assert tool is None


def test_near_rt_stays_within_the_slice_policy_in_force():
    tool, args = decide_action(_invocation(
        "near_rt_ric", share=40.0, util=1.0, spare=50.0,
        controls={"policy_min": 30, "policy_max": 55}))
    assert tool == "adjust_prb_allocation"
    assert args["prb_percentage"] <= 55                # capped by the policy max


def test_non_rt_sets_a_consistent_policy():
    tool, args = decide_action(_invocation("non_rt_ric", share=40.0, util=1.0, spare=30.0))
    assert tool == "update_slice_resource_policy"
    assert 5 <= args["min_prb_ratio_pct"] <= 80
    assert args["min_prb_ratio_pct"] <= args["max_prb_ratio_pct"] <= 100
    assert args["min_prb_ratio_pct"] <= 40             # never above the share in force (no conflict)


async def test_heuristic_controller_runs_the_closed_loop(frame, services, tmp_path):  # noqa: F811
    """The rule-based controller acts through the same governance and tools:
    its PRB action is approved, executed and resolves the eMBB violation."""
    frame = frame.copy()
    embb = frame.slice_id == "eMBB"
    frame.loc[embb, "dl_throughput_per_ue_mbps"] = 0.12 * frame.loc[embb, "slice_prb"]
    bank = TraceBank.from_frame(frame)

    settings = RunSettings(ric_controller="heuristic", governance_llm_review=False,
                           forced_tool_calls=False, knowledge_search=False)
    async with closed_loop(bank) as (emulator, mcp_clients):
        await run_loop.run_loop(
            run_loop.RunConfig(run_id="heur", scenario=str(tmp_path / "e2e.json"),
                               steps=3, results_dir=tmp_path / "results", settings=settings),
            emulator=emulator, mcp_clients=mcp_clients)

    repo = services["repo"]
    run = repo.runs.find_one({"_id": "heur"})
    assert run["status"] == "finished"
    docs = list(repo.records.find({"run_id": "heur"}))
    assert docs, "no violated record was processed"
    actions = [a for doc in docs for agent in (doc.get("agents") or {}).values()
               for a in (agent.get("actions") or [])]
    assert actions, "the heuristic controller took no action"
    # At least one rule-chosen action went through the real governance gate and
    # ran on the RAN.
    executed = [a for a in actions
                if a["governance"]["approved"] and a["execution"]["status"] == "executed"]
    assert executed, "no heuristic action was approved and executed"
    # The run produced the same result files the LLM path does.
    metrics = json.loads((tmp_path / "results" / "heur" / "metrics.json").read_text())
    assert "closed_loop" in metrics
