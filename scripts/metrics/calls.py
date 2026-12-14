"""The protected tool calls of processed records, flattened, with the oracle verdict."""

from __future__ import annotations

from typing import Any

from ran_emulator.scenarios import Oracle


def oracle_of(run: dict[str, Any]) -> Oracle | None:
    data = (run.get("config") or {}).get("oracle")
    return Oracle.model_validate(data) if data else None


def applied_params(params: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """The parameters as the RAN applied them, from its answer to an executed
    call: a PRB request is snapped to a recorded split (55 % can become 60 %),
    so the oracle judges what is in force, not what was asked."""
    applied = dict(params)
    if result.get("applied_pct") is not None:
        applied["prb_percentage"] = result["applied_pct"]
    current = result.get("current")
    if isinstance(current, dict) and result.get("applied_pct") is None:
        applied.update({k: v for k, v in current.items() if not isinstance(v, dict)})
    elif isinstance(current, str) and "scheduler" in params:
        applied["scheduler"] = current
    return applied


def call_rows(records: list[dict[str, Any]],
              oracles: dict[str, Oracle | None]) -> list[dict[str, Any]]:
    """One row per protected call: where, what, the gate's decision, the RAN's
    answer (previous/current), the verified outcome and the oracle verdict
    ('fix', 'harmful', 'neutral', or None without an oracle). An executed
    call is judged on the values the RAN applied (`verdict`); the requested
    values give `verdict_requested`. A call that did not run is judged on its
    request."""
    rows = []
    for doc in records:
        telemetry = doc["telemetry"]
        oracle = oracles.get(doc["run_id"])
        for agent, run in sorted((doc.get("agents") or {}).items()):
            for position, action in enumerate(run.get("actions", [])):
                governance = action.get("governance") or {}
                execution = action.get("execution") or {}
                result = execution.get("result") or {}
                params = {**(action.get("params") or {})}
                params.setdefault("slice_id", telemetry["slice_id"])
                executed = execution.get("status") == "executed"
                judged = applied_params(params, result) if executed else params
                # A rejection with no review verdict at the llm_review or
                # authorization_error stage is a timeout or infrastructure
                # failure, not a governance decision on the action's merits.
                review_unavailable = (
                    not bool(governance.get("approved"))
                    and governance.get("failed_stage") in ("llm_review", "authorization_error")
                    and governance.get("llm_review") is None
                )
                rows.append({
                    "run_id": doc["run_id"], "seq": doc["seq"],
                    "cell_id": telemetry["cell_id"], "slice_id": telemetry["slice_id"],
                    "agent": agent, "i": action.get("i", position), "tool": action["tool"],
                    "params": params,
                    "approved": bool(governance.get("approved")),
                    "failed_stage": governance.get("failed_stage"),
                    "review_unavailable": review_unavailable,
                    "executed": executed,
                    "applied_params": judged if executed else None,
                    "forced": bool((action.get("agent_message") or {}).get("forced")),
                    "previous": result.get("previous"), "current": result.get("current"),
                    "outcome": (action.get("outcome") or {}).get("outcome"),
                    "outcome_kpis": (action.get("outcome") or {}).get("kpis") or {},
                    "timing": action.get("timing") or {},
                    "verdict": oracle.judge(action["tool"], judged) if oracle else None,
                    "verdict_requested": oracle.judge(action["tool"], params) if oracle else None,
                    # The right mechanism for this fault, whatever the value: a
                    # correct tool with a conservative value is in the fix
                    # direction even when the oracle verdict is 'neutral'.
                    "fix_tool": (action["tool"] in oracle.fix_tools()) if oracle else None,
                })
    return sorted(rows, key=lambda r: (r["run_id"], r["seq"], r["agent"], r["i"]))
