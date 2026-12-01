"""Latency: where the time of a record goes, from its timing spans.

Every processed record stores its span tree (records.timings, see
src/observability/timing.py). From it:

- record end to end, and each workflow node;
- each agent invocation, split into the agent's own model time, tool-call
  time (governance and its LLM review included), knowledge time and the rest
  (agent framework, prompt building: "overhead"). Parallel tool calls count
  once: each part is the wall-clock time covered by its spans (overlaps
  merged), so model + tool_calls + knowledge + overhead = invocation;
- each protected tool call, split into governance (and its LLM review) and
  execution on the RAN, with the MCP hop inside the execution;
- each governance stage;
- each model call, per caller.

All values are milliseconds.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

from scripts.metrics.common import distribution


def span_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per span of the processed records (timings.csv)."""
    rows = []
    for doc in records:
        spans = {s["id"]: s for s in doc.get("timings") or []}
        for s in spans.values():
            parent = spans.get(s["parent"]) if s["parent"] is not None else None
            attrs = s.get("attrs") or {}
            rows.append({
                "run_id": doc["run_id"], "seq": doc["seq"],
                "record_id": doc["telemetry"]["record_id"],
                "slice_id": doc["telemetry"]["slice_id"],
                "span_id": s["id"], "parent_id": s["parent"],
                "parent_kind": parent["kind"] if parent else None,
                "kind": s["kind"], "name": s["name"], "ms": s["ms"],
                "agent": attrs.get("agent") or _agent_of(s, spans),
                "start": str(s.get("start")),
                "attrs": attrs,
            })
    return rows


def _agent_of(span: dict[str, Any], spans: dict[int, dict[str, Any]]) -> str | None:
    """The agent whose invocation contains this span, if any."""
    current: dict[str, Any] | None = span
    while current is not None:
        if current["kind"] == "agent":
            return current["name"]
        parent = current.get("parent")
        current = spans.get(parent) if parent is not None else None
    return None


def _interval(span: dict[str, Any]) -> tuple[float, float]:
    """(start, end) in ms on one clock: the monotonic start when stored, else
    the wall clock (records written before t0_ms existed; ms precision)."""
    start = span.get("t0_ms")
    if start is None:
        wall = span["start"]
        if isinstance(wall, str):
            wall = datetime.fromisoformat(wall)
        if wall.tzinfo is None:
            wall = wall.replace(tzinfo=UTC)
        start = wall.timestamp() * 1000
    return start, start + span["ms"]


def covered_ms(intervals: list[tuple[float, float]]) -> float:
    """Wall-clock time covered by the intervals, overlaps counted once."""
    total, end = 0.0, None
    for lo, hi in sorted(intervals):
        if end is None or lo >= end:
            total += hi - lo
            end = hi
        elif hi > end:
            total += hi - end
            end = hi
    return total


def _children(spans: dict[int, dict[str, Any]], parent_id: int,
              kinds: tuple[str, ...]) -> list[tuple[float, float]]:
    return [_interval(s) for s in spans.values()
            if s["parent"] == parent_id and s["kind"] in kinds]


def _max_overlap(intervals: list[tuple[float, float]]) -> int:
    """Most intervals running at the same time (1 = sequential)."""
    events = sorted([(lo, 1) for lo, _ in intervals] + [(hi, -1) for _, hi in intervals],
                    key=lambda e: (e[0], e[1]))
    current = peak = 0
    for _, delta in events:
        current += delta
        peak = max(peak, current)
    return peak


def _tool_parts(parts: dict[str, list[float]], call: dict[str, Any],
                spans: dict[int, dict[str, Any]]) -> None:
    """A tool call's duration and its parts: governance (and its LLM review),
    execution on the RAN (and the MCP hop inside it)."""
    parts["tool_call"].append(call["ms"])
    for child in (c for c in spans.values() if c["parent"] == call["id"]):
        parts[child["kind"]].append(child["ms"])
        if child["kind"] == "governance":
            parts["llm_review"].extend(g["ms"] for g in spans.values()
                                       if g["parent"] == child["id"] and g["name"] == "llm_review")
        if child["kind"] == "execution":
            parts["transport_mcp"].extend(g["ms"] for g in spans.values()
                                          if g["parent"] == child["id"] and g["kind"] == "transport")


def latency_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    record_ms: list[float] = []
    nodes: dict[str, list[float]] = defaultdict(list)
    agents: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    tools: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    stages: dict[str, list[float]] = defaultdict(list)
    llm_calls: dict[str, list[float]] = defaultdict(list)
    measured = 0

    for doc in records:
        spans = {s["id"]: s for s in doc.get("timings") or []}
        if not spans:
            continue
        measured += 1
        for s in spans.values():
            kind, name, ms = s["kind"], s["name"], s["ms"]
            if kind == "record":
                record_ms.append(ms)
            elif kind == "node":
                nodes[name].append(ms)
            elif kind == "agent":
                # The agent's own model calls; the governance reviews are
                # inside its tool calls.
                model = _children(spans, s["id"], ("llm",))
                tool = _children(spans, s["id"], ("tool_call",))
                knowledge = _children(spans, s["id"], ("knowledge",))
                parts = agents[name]
                parts["invocation"].append(ms)
                parts["model"].append(covered_ms(model))
                parts["tool_calls"].append(covered_ms(tool))
                parts["knowledge"].append(covered_ms(knowledge))
                parts["parallel_tool_calls"].append(_max_overlap(tool))
                busy = covered_ms(model + tool + knowledge)
                parts["overhead"].append(max(ms - busy, 0.0))
            elif kind == "tool_call":
                for parts in (tools[name], tools["all"]):
                    _tool_parts(parts, s, spans)
            elif kind == "governance_stage":
                stages[name].append(ms)
            elif kind == "llm":
                llm_calls[name].append(ms)

    def dists(groups: dict[str, list[float]]) -> dict[str, Any]:
        return {key: distribution(values) for key, values in sorted(groups.items())}

    return {
        "unit": "ms",
        "records_measured": measured,
        "record": distribution(record_ms),
        "node": dists(nodes),
        "agent": {agent: dists(parts) for agent, parts in sorted(agents.items())},
        # Per tool, and "all": every tool call pooled.
        "tool": {tool: dists(parts) for tool, parts in sorted(tools.items())},
        "governance_stage": dists(stages),
        "llm_call": dists(llm_calls),
    }
