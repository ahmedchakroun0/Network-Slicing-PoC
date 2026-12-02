"""Timing spans: how long each part of a record's processing took.

A span is one timed piece of work (a workflow node, an agent invocation, a
model call, a tool call, a governance stage, the execution on the RAN). Spans
nest: a span opened inside another one is its child. The spans of one record
are collected by `collect()`, which RecordWorkflow.run opens, and stored with
the record (records.timings) for the evaluation (scripts/evaluate_run.py).

Durations use perf_counter_ns (monotonic). `start` is the wall clock, to
place spans on a timeline; `t0_ms` is the monotonic start (perf_counter, ms),
precise enough to tell which spans overlapped (parallel tool calls). Outside `collect()` a span records nothing and
costs almost nothing, so components can always open spans.

    with span("tool_call", tool_name, agent="near_rt_ric") as attrs:
        ...
        attrs["approved"] = True          # attributes known only at the end
"""

from __future__ import annotations

import contextlib
import itertools
import time
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

# Span kinds (the evaluation groups by them).
RECORD, NODE, AGENT, LLM = "record", "node", "agent", "llm"
TOOL_CALL, GOVERNANCE, GOVERNANCE_STAGE, EXECUTION = (
    "tool_call", "governance", "governance_stage", "execution")
KNOWLEDGE, TRANSPORT = "knowledge", "transport"


@dataclass(slots=True)
class Span:
    id: int
    parent: int | None
    kind: str
    name: str
    start: datetime
    ms: float
    attrs: dict[str, Any] = field(default_factory=dict)
    t0_ms: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class SpanSink:
    """The spans of one record, in the order they finished."""

    def __init__(self) -> None:
        self.spans: list[Span] = []
        self._ids = itertools.count(1)

    def next_id(self) -> int:
        return next(self._ids)

    def add(self, span: Span) -> None:
        self.spans.append(span)

    def as_dicts(self) -> list[dict[str, Any]]:
        return [s.as_dict() for s in sorted(self.spans, key=lambda s: s.id)]

    def total_ms(self, kind: str) -> float:
        return sum(s.ms for s in self.spans if s.kind == kind)


_SINK: ContextVar[SpanSink | None] = ContextVar("span_sink", default=None)
_PARENT: ContextVar[int | None] = ContextVar("span_parent", default=None)


def current_sink() -> SpanSink | None:
    return _SINK.get()


@contextlib.contextmanager
def collect() -> Iterator[SpanSink]:
    """Collect the spans opened inside this block (one record)."""
    sink = SpanSink()
    sink_token, parent_token = _SINK.set(sink), _PARENT.set(None)
    try:
        yield sink
    finally:
        _PARENT.reset(parent_token)
        _SINK.reset(sink_token)


@contextlib.contextmanager
def span(kind: str, name: str, **attrs: Any) -> Iterator[dict[str, Any]]:
    """Time the block. Yields the attribute dict, which the block may extend."""
    sink = _SINK.get()
    if sink is None:
        yield attrs
        return
    span_id, parent = sink.next_id(), _PARENT.get()
    started_at, t0 = datetime.now(UTC), time.perf_counter_ns()
    token = _PARENT.set(span_id)
    try:
        yield attrs
    except BaseException as exc:
        attrs.setdefault("error", type(exc).__name__)
        raise
    finally:
        _PARENT.reset(token)
        sink.add(Span(span_id, parent, kind, name, started_at,
                      (time.perf_counter_ns() - t0) / 1e6, attrs, t0 / 1e6))


class OpenSpan:
    """A span started and ended in different calls (model callbacks)."""

    __slots__ = ("sink", "id", "parent", "kind", "name", "started_at", "t0", "attrs")

    def __init__(self, kind: str, name: str, **attrs: Any) -> None:
        self.sink = _SINK.get()
        self.id = self.sink.next_id() if self.sink is not None else 0
        self.parent = _PARENT.get()
        self.kind, self.name, self.attrs = kind, name, attrs
        self.started_at, self.t0 = datetime.now(UTC), time.perf_counter_ns()

    def end(self, **attrs: Any) -> None:
        if self.sink is None:
            return
        self.attrs.update(attrs)
        self.sink.add(Span(self.id, self.parent, self.kind, self.name, self.started_at,
                           (time.perf_counter_ns() - self.t0) / 1e6, self.attrs,
                           self.t0 / 1e6))


def export(sink: SpanSink) -> list[dict[str, Any]]:
    """The sink's spans as JSON, for a service to return to its caller."""
    return [{**s, "start": s["start"].isoformat()} for s in sink.as_dicts()]


def graft(spans: list[dict[str, Any]] | None) -> None:
    """Add the spans a service returned (export) to the current record, under
    the current span, with ids of this record."""
    sink = _SINK.get()
    if sink is None or not spans:
        return
    ids = {s["id"]: sink.next_id() for s in spans}
    parent = _PARENT.get()
    for s in spans:
        sink.add(Span(ids[s["id"]], ids.get(s["parent"], parent), s["kind"], s["name"],
                      datetime.fromisoformat(s["start"]), s["ms"], s["attrs"], s["t0_ms"]))
