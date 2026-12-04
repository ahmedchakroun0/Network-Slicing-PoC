"""slice_id is set by the system from the invocation context, not chosen by
the model: the model's schema leaves it out, and the authorization middleware
binds it before governance and the tool. Cell-wide tools get none."""

import json

import pytest
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage

from agents.ran_trust_governance import RANTrustGovernanceAgent
from middleware.ran_authorisation import RAN_AUDIT, AuditSink, RANAuthorizationMiddleware
from ric_tools.client import model_schema
from ric_tools.registry import ARG_MODELS, TOOL_SPECS

CONTEXT = {
    "target": "bs2",
    "slice_id": "eMBB",
    "sla_analysis": {"violations": ["throughput"]},
}
REASONING = {
    "rationale": "throughput below budget",
    "expected_effect": "throughput up",
    "confidence": 0.6,
}


@pytest.mark.parametrize("spec", TOOL_SPECS, ids=lambda s: s.name)
def test_the_model_never_sees_slice_id(spec):
    schema = model_schema(ARG_MODELS[spec.name].model_json_schema())
    assert "slice_id" not in schema["properties"]
    assert "slice_id" not in schema["required"]
    assert "target" in schema["required"]


async def _call(tool, args):
    """Run one protected call; returns what reached the tool and the audit."""
    request = ToolCallRequest(
        tool_call={"name": tool, "args": {**args, **REASONING}, "id": "c1"},
        tool=None,
        state={"agent_invocation": {"agent": "near_rt_ric", "context": CONTEXT}},
        runtime=None,
    )
    sent = []

    async def handler(req):
        sent.append(req.tool_call["args"])
        return ToolMessage(content=json.dumps({"status": "success"}), tool_call_id="c1")

    audit = AuditSink()
    token = RAN_AUDIT.set(audit)
    try:
        mw = RANAuthorizationMiddleware(RANTrustGovernanceAgent(use_llm=False))
        await mw.awrap_tool_call(request, handler)
    finally:
        RAN_AUDIT.reset(token)
    # The model's own message keeps what it sent.
    assert request.tool_call["args"] == {**args, **REASONING}
    return sent, audit.actions[0]


@pytest.mark.parametrize("from_model", [{}, {"slice_id": "URLLC"}], ids=["absent", "wrong"])
async def test_a_slice_tool_gets_the_invocation_slice(from_model):
    sent, action = await _call(
        "adjust_prb_allocation", {"target": "bs2", "prb_percentage": 60, **from_model}
    )
    assert action.governance["approved"], action.governance
    assert [a["slice_id"] for a in sent] == ["eMBB"]
    assert action.params == {"slice_id": "eMBB", "prb_percentage": 60}


async def test_a_cell_wide_tool_gets_no_slice():
    sent, action = await _call("optimize_scheduler", {"target": "bs2", "scheduler": "waterfilling"})
    assert action.governance["approved"], action.governance
    assert "slice_id" not in sent[0]
    assert action.params == {"scheduler": "waterfilling"}


async def test_the_target_is_still_checked_not_bound():
    sent, action = await _call("adjust_prb_allocation", {"target": "bs9", "prb_percentage": 60})
    assert sent == []
    assert action.governance["failed_stage"] == "policy_trust"
