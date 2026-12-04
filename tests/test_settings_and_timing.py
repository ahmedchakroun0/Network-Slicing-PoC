"""Run settings (src/core/settings.py) and timing spans (src/observability/timing.py)."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage

import scripts.run_loop as run_loop
from agents.near_rt_ric_agent import NearRTRICAgent
from agents.ran_trust_governance import RANTrustGovernanceAgent
from middleware.ran_authorisation import RAN_AUDIT, AuditSink, RANAuthorizationMiddleware
from ran_emulator.traces import TraceBank
from src.core.settings import RunSettings, load_settings, parse_override, use_settings
from src.observability.timing import collect, span
from tests.test_end_to_end import SCENARIO, closed_loop, services  # noqa: F401
from tests.test_v3_live_run_fixes import CTX, _proposal, _Req

REASONING = {"rationale": "throughput below budget", "expected_effect": "throughput up",
             "confidence": 0.6}


# ------------------------------------------------------------------ settings

def test_settings_defaults_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("MAX_PROTECTED_CALLS_PER_INVOCATION", "7")
    monkeypatch.setenv("MEMORY_MAX_RECORDS", "12")
    settings = RunSettings()
    assert settings.max_protected_calls == 7 and settings.memory_max_records == 12
    assert RunSettings(governance_llm_review=False).overrides() == {"governance_llm_review": False}


def test_overrides_and_config_files(tmp_path):
    assert parse_override("governance_llm_review=false") == ("governance_llm_review", False)
    assert parse_override("max_protected_calls=3") == ("max_protected_calls", 3)
    assert parse_override("temperature=0.7") == ("temperature", 0.7)
    with pytest.raises(ValueError):
        parse_override("no_such_setting=1")
    path = tmp_path / "run.yaml"
    path.write_text("settings:\n  working_memory: false\n  max_protected_calls: 4\n")
    settings = load_settings(str(path), ["max_protected_calls=2"])
    assert settings.working_memory is False and settings.max_protected_calls == 2
    with pytest.raises(ValueError):
        load_settings(None, None, base={"bogus": 1})


async def test_call_cap_follows_the_run_and_each_call_is_timed():
    mw = RANAuthorizationMiddleware(RANTrustGovernanceAgent(use_llm=False))

    async def handler(req):
        return ToolMessage(content=json.dumps({"status": "success"}),
                           tool_call_id=req.tool_call["id"])

    audit = AuditSink()
    token = RAN_AUDIT.set(audit)
    try:
        with use_settings(RunSettings(max_protected_calls=1)):
            for i, tool in enumerate(("adjust_power_control", "optimize_handover")):
                param = {"power_offset_db": 3.0} if i == 0 else {"handover_margin_db": 2.0}
                await mw.awrap_tool_call(
                    _Req(tool, {"target": "bs2", **param, **REASONING}, f"c{i}", "near_rt_ric"),
                    handler)
    finally:
        RAN_AUDIT.reset(token)
    first, second = audit.actions
    assert first.execution["status"] == "executed"
    assert second.governance["failed_stage"] == "invocation_limit"
    assert "at most 1 protected calls" in second.governance["reason"]
    # Timing: an executed call has all three parts; a capped one never reached governance.
    assert first.timing["total_ms"] >= first.timing["execution_ms"] >= 0
    assert first.timing["governance_ms"] is not None
    assert second.timing["governance_ms"] is None and second.timing["execution_ms"] is None


class _NoLLM:
    def with_structured_output(self, schema):
        return self

    async def ainvoke(self, *_):
        raise AssertionError("the LLM review must not run")


async def test_the_review_switch_skips_stage_5():
    governance = RANTrustGovernanceAgent(llm=_NoLLM())     # use_llm=True by default
    proposal = _proposal("adjust_power_control", {"power_offset_db": 3.0}, "near_rt_ric")
    with use_settings(RunSettings(governance_llm_review=False)):
        decision = await governance.authorize(proposal)
    assert decision.approved and "llm_review" not in decision.checks_passed
    # Outside the run the review runs (here it fails, so the call is rejected: fail closed).
    assert (await governance.authorize(proposal)).failed_stage == "llm_review"


class _ModelRequest:
    messages: list = []
    tools: list = []

    def __init__(self) -> None:
        self.overrides: list[dict] = []

    def override(self, **kwargs):
        self.overrides.append(kwargs)
        return self


async def test_the_forcing_switch():
    mw = RANAuthorizationMiddleware(RANTrustGovernanceAgent(use_llm=False))

    async def handler(_request):
        return AIMessage(content="no tool call")

    request = _ModelRequest()
    with use_settings(RunSettings(forced_tool_calls=False)):
        reply = await mw.awrap_model_call(request, handler)
    assert reply.content == "no tool call" and request.overrides == []
    forced = _ModelRequest()
    await mw.awrap_model_call(forced, handler)
    assert forced.overrides[0] == {"tool_choice": "auto"}      # forcing on by default


def test_the_knowledge_switch():
    agent = NearRTRICAgent(action_tools=[])
    assert agent.tools == []  # knowledge search is off by default
    with use_settings(RunSettings(knowledge_search=True)):
        assert [t.name for t in agent.tools] == ["search_ran_knowledge"]
    with use_settings(RunSettings(knowledge_search=False)):
        assert agent.tools == []


def test_non_rt_policy_needs_only_an_active_violation():
    # The persistence gate was removed: a Non-RT policy action is justified by
    # an active SLA violation alone, regardless of how long it has persisted.
    governance = RANTrustGovernanceAgent(use_llm=False)
    proposal = _proposal("update_slice_resource_policy",
                         {"slice_id": "eMBB", "min_prb_ratio_pct": 20, "max_prb_ratio_pct": 60},
                         "non_rt_ric")
    proposal.invocation_context["invocation"]["context"] = {**CTX, "persistence": {"throughput": 1}}
    assert governance._check_sla(proposal, {}) is None
    # No violation at all is still rejected.
    proposal.invocation_context["invocation"]["context"] = {**CTX, "sla_analysis": {"violations": []}}
    assert governance._check_sla(proposal, {}) is not None


# --------------------------------------------------------------------- spans

def test_spans_nest_and_record_nothing_outside_a_collection():
    with span("node", "free"):                       # no sink: a no-op
        pass
    with collect() as sink, span("record", "r"), span("node", "a"), span("llm", "m") as attrs:
        attrs["tokens"] = 3
    (llm, node, record) = sink.spans
    assert record.parent is None and node.parent == record.id and llm.parent == node.id
    assert llm.attrs == {"tokens": 3} and record.ms >= node.ms >= llm.ms


def _closed_loop_frame(frame):
    frame = frame.copy()
    embb = frame.slice_id == "eMBB"
    frame.loc[embb, "dl_throughput_per_ue_mbps"] = 0.12 * frame.loc[embb, "slice_prb"]
    return TraceBank.from_frame(frame)


async def test_a_run_stores_spans_steps_and_its_configuration(frame, services, tmp_path):  # noqa: F811
    oracle = {"faults": [{"cell": "bs2", "slice": "eMBB", "kpis": ["throughput"],
                          "cause": "prb_starvation"}]}
    scenario = tmp_path / "with_oracle.json"
    scenario.write_text(json.dumps({**SCENARIO, "name": "e2e", "oracle": oracle}))
    settings = RunSettings(governance_llm_review=False, max_protected_calls=5)
    async with closed_loop(_closed_loop_frame(frame)) as (emulator, mcp_clients):
        await run_loop.run_loop(
            run_loop.RunConfig(run_id="t", scenario=str(scenario), steps=2, settings=settings,
                               experiment="exp", variant="no_review", repeat=0),
            emulator=emulator, mcp_clients=mcp_clients)
    repo = services["repo"]

    config = repo.runs.find_one({"_id": "t"})["config"]
    assert config["settings"]["governance_llm_review"] is False
    assert config["overrides"] == {"governance_llm_review": False, "max_protected_calls": 5}
    assert (config["experiment"], config["variant"], config["repeat"]) == ("exp", "no_review", 0)
    assert len(config["config_hash"]) == 16 and config["oracle"]["faults"][0]["slice"] == "eMBB"

    # Every record of every step is in the KPI series, healthy ones included.
    steps = list(repo.steps.find({"run_id": "t"}))
    assert len(steps) == 6 and {s["outcome"] for s in steps} == {"done", "skipped"}
    assert all(s["ms"] > 0 for s in steps)

    (doc,) = repo.records.find({"run_id": "t"})
    spans = {s["id"]: s for s in doc["timings"]}
    (root,) = [s for s in spans.values() if s["parent"] is None]
    assert root["kind"] == "record"
    for s in spans.values():                     # children fit inside their parent
        children = [c["ms"] for c in spans.values() if c["parent"] == s["id"]]
        assert sum(children) <= s["ms"] + 1.0
    (call,) = [s for s in spans.values() if s["kind"] == "tool_call"]
    kinds = {s["kind"] for s in spans.values() if s["parent"] == call["id"]}
    assert kinds == {"governance", "execution"} and call["attrs"]["approved"] is True
    stages = [s["name"] for s in spans.values() if s["kind"] == "governance_stage"]
    assert stages == ["schema", "policy_trust", "sla", "resource_safety"]   # review off
    assert any(s["kind"] == "transport" and s["name"] == "mcp" for s in spans.values())
    (action,) = doc["agents"]["near_rt_ric"]["actions"]
    assert set(action["timing"]) == {"total_ms", "governance_ms", "execution_ms"}


async def test_a_run_without_working_memory(frame, services, tmp_path):  # noqa: F811
    (tmp_path / "e2e.json").write_text(json.dumps(SCENARIO))
    async with closed_loop(_closed_loop_frame(frame)) as (emulator, mcp_clients):
        await run_loop.run_loop(
            run_loop.RunConfig(run_id="nomem", scenario=str(tmp_path / "e2e.json"), steps=2,
                               settings=RunSettings(working_memory=False)),
            emulator=emulator, mcp_clients=mcp_clients)
    assert await services["redis"].keys("*") == []
    assert services["repo"].runs.find_one({"_id": "nomem"})["status"] == "finished"


def test_the_output_token_cap_reaches_the_model(monkeypatch):
    from src.core import llm

    monkeypatch.setenv("LITELLM_API_BASE", "http://gateway")
    monkeypatch.setenv("LITELLM_API_KEY", "k")
    with use_settings(RunSettings(model="m", max_output_tokens=1024)):
        assert llm.create_llm().max_tokens == 1024


def test_a_call_cut_at_the_token_limit_is_flagged():
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, LLMResult

    from src.core.llm import ProviderGuard

    guard = ProviderGuard()
    guard.on_chat_model_start({}, [], run_id="1", tags=["governance"])
    message = AIMessage(content="...", usage_metadata={"input_tokens": 5, "output_tokens": 9,
                                                       "total_tokens": 14})
    guard.on_llm_end(LLMResult(generations=[[ChatGeneration(
        message=message, generation_info={"finish_reason": "length"})]]), run_id="1")
    usage = guard.take_usage()
    assert usage["truncated_calls"] == 1
    assert usage["by_caller"]["governance_review"]["truncated_calls"] == 1


def test_the_reviewer_sees_what_the_tool_does():
    from agents.ran_trust_governance import RANTrustGovernanceAgent as Gov

    messages = Gov._build_review_messages(
        _proposal("adjust_qos_parameters", {"slice_id": "eMBB", "priority_level": 1},
                  "near_rt_ric"), {"slice_id": "eMBB", "priority_level": 1})
    human = messages[1][1]
    assert "borrow the PRBs the cell's other slices leave idle" in human


MEMORY = {"actions": [{"tool": "adjust_prb_allocation", "params": {"prb_percentage": 50},
                       "status": "executed"}],
          "slice_outcomes": [{"tool": "adjust_prb_allocation", "outcome": "improved",
                              "before": {"throughput": 1.457}, "after": {"throughput": 2.868}}]}


def test_the_reviewer_sees_the_agents_working_memory():
    # Live run: the agent cited "throughput improved from 1.457 to 2.868"
    # (its working memory) and the reviewer, without that memory, rejected it
    # as not in the context.
    from agents.ran_trust_governance import RANTrustGovernanceAgent as Gov

    proposal = _proposal("adjust_prb_allocation", {"slice_id": "eMBB", "prb_percentage": 60},
                         "near_rt_ric")
    proposal.invocation_context["working_memory"] = MEMORY
    system, human = (text for _, text in Gov._build_review_messages(
        proposal, {"slice_id": "eMBB", "prb_percentage": 60}))
    assert "<working_memory>" in human and "2.868" in human
    assert "grounded when the working_memory" in system


@pytest.mark.asyncio
async def test_governance_gets_the_working_memory_the_agent_was_given():
    from tests.test_v3_live_run_fixes import _prb_call

    seen = []

    class Spy(RANTrustGovernanceAgent):
        async def authorize(self, proposal):
            seen.append(proposal.invocation_context)
            return await super().authorize(proposal)

    async def handler(req):
        return ToolMessage(content=json.dumps({"status": "success"}),
                           tool_call_id=req.tool_call["id"])

    request = _prb_call(60, "a")
    request.state["working_memory"] = MEMORY
    token = RAN_AUDIT.set(AuditSink())
    try:
        await RANAuthorizationMiddleware(Spy(use_llm=False)).awrap_tool_call(request, handler)
    finally:
        RAN_AUDIT.reset(token)
    assert seen[0]["working_memory"] == MEMORY
    assert seen[0]["invocation"]["agent"] == "near_rt_ric"


def test_the_governance_review_has_its_own_output_cap(monkeypatch):
    from agents.ran_trust_governance import RANTrustGovernanceAgent
    from src.core import llm

    monkeypatch.setenv("LITELLM_API_BASE", "http://localhost:4000")
    monkeypatch.setenv("LITELLM_API_KEY", "k")
    caps = []
    real = llm.create_llm

    def recording(model=None, max_tokens=None):
        chat = real(model=model, max_tokens=max_tokens)
        caps.append(chat.max_tokens)
        return chat

    monkeypatch.setattr(llm, "create_llm", recording)
    governance = RANTrustGovernanceAgent()
    for cap in (512, 512, 1024):
        with use_settings(RunSettings(model="m", governance_review_max_output_tokens=cap)):
            governance._get_reviewer()
    assert caps == [512, 1024]
