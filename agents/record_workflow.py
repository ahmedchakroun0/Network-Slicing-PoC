"""Workflow of one telemetry record, as a LangGraph StateGraph.

    START -> ingest -+-(no violation)-> skip_healthy -> END
                     +-(violation)----> monitoring -> near_rt_ric? -> non_rt_ric? -> finalize -> END

The state (RecordState) is shared by the nodes of ONE record and lives only
for that record's run. Memory across records stays in Redis (working memory)
and the results in MongoDB; each node does its own small writes there.

- ingest        SLA analysis, base-station configuration and persistence
                (Redis); verifies the slice's executed actions that are due
                (src/memory/verification.py); opens the record document
                (MongoDB) on a violation.
- skip_healthy  no violation: the slice history keeps the record, no agent.
- monitoring    the Monitoring Agent's decision (LLM + deterministic routing).
- near_rt_ric / non_rt_ric
                one node per selected RIC agent, Near-RT first: the Non-RT RIC
                sees the Near-RT calls of this record in its working memory.
                The trusted context comes from the state and the working
                memory (active controls), never from the LLM.
- finalize      closes the record document and counts it on the run.

One graph run per record gives one LangSmith trace per record (when tracing
is enabled), with every node and LLM call nested under it.
"""

import logging
import operator
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from agents.monitoring_agent import MonitoringAgent
from src.core.settings import setting
from src.memory.verification import verify
from src.memory.working_memory import RedisWorkingMemory
from src.observability.logging import log_context
from src.observability.timing import NODE, RECORD, SpanSink, collect, span
from src.repositories.mongo_repository import MongoRepository
from src.schema.monitoring import AgentName, MonitoringDecision, SLAAnalysis, TelemetryRecord
from src.schema.working_memory import ActionOutcome, RecordEvent

logger = logging.getLogger(__name__)

# Order in which the selected RIC agents run within one record.
AGENT_ORDER: tuple[AgentName, ...] = ("near_rt_ric", "non_rt_ric")


class RecordState(TypedDict, total=False):
    # Input
    record: TelemetryRecord
    seq: int
    # Set by deterministic code (ingest)
    sla_analysis: SLAAnalysis
    persistence: dict[str, int]
    slice_state: dict[str, Any]
    outcomes: list[ActionOutcome]
    # Set by the Monitoring Agent
    decision: MonitoringDecision
    # One entry per invoked RIC agent: its typed result (None on failure)
    agent_results: Annotated[dict[str, Any], operator.or_]
    outcome: Literal["skipped", "done", "failed"]


def slice_state(record: TelemetryRecord) -> dict[str, Any]:
    """Configuration and resource context the RIC agents and governance get."""
    return {
        "slice_prb": record.slice_prb,
        "cell_prb": record.cell_prb,
        "slice_prb_share_pct": round(100 * record.slice_prb / record.cell_prb, 1),
        "prb_utilisation": record.prb_utilisation,
        "cell_spare_prb": record.cell_spare_prb,
        "scheduler": record.scheduler,
        "active_ues": record.active_ues,
        "dl_cqi": record.dl_cqi,
        "dl_mcs": record.dl_mcs,
        "ul_sinr_db": record.ul_sinr_db,
    }


def trusted_context(state: RecordState) -> dict[str, Any]:
    """Context the RIC agents and the governance gate depend on, built from
    the state (deterministic code) only."""
    record = state["record"]
    return {
        "target": record.cell_id,
        "slice_id": record.slice_id,
        "window_start_s": record.window_start_s,
        "sla_analysis": state["sla_analysis"].model_dump(mode="json"),
        "persistence": state["persistence"],
        "slice_state": state["slice_state"],
    }


def _status(result: Any) -> str | None:
    if result is None:
        return "error"
    if isinstance(result, dict):
        return result.get("status")
    return getattr(result, "status", None)


def _timed(name: str, node):
    """The node, timed as a `node` span (the name stays the node's, for traces)."""

    async def timed(state: RecordState) -> dict[str, Any]:
        with span(NODE, name):
            return await node(state)

    timed.__name__ = name
    return timed


def _executed(results: dict[str, Any]) -> bool:
    """True once some RIC agent on this record has executed an action.

    A held ("no_action"), rejected or errored agent changed nothing on the
    RAN, so it does not count: the next selected agent still gets a turn.
    """
    return any(_status(result) == "completed" for result in results.values())


class RecordWorkflow:
    """Builds and runs the record graph of one dataset run."""

    def __init__(
        self,
        monitoring: MonitoringAgent,
        memory: RedisWorkingMemory | None,
        mongo_repository: MongoRepository | None = None,
        run_id: str | None = None,
    ) -> None:
        self.monitoring = monitoring
        self.memory = memory
        self.store = mongo_repository if run_id is not None else None
        self.run_id = run_id
        self.graph = self._build()

    def _build(self):
        graph = StateGraph(RecordState)
        graph.add_node("ingest", _timed("ingest", self.ingest))
        graph.add_node("skip_healthy", _timed("skip_healthy", self.skip_healthy))
        graph.add_node("monitoring", _timed("monitoring", self.monitoring_decision))
        for agent in AGENT_ORDER:
            graph.add_node(agent, _timed(agent, self._ric_node(agent)))
        graph.add_node("finalize", _timed("finalize", self.finalize))

        graph.add_edge(START, "ingest")
        graph.add_conditional_edges("ingest", self._route_violation, ["monitoring", "skip_healthy"])
        graph.add_edge("skip_healthy", END)
        for position, node in enumerate(("monitoring", *AGENT_ORDER)):
            later = list(AGENT_ORDER[position:])
            graph.add_conditional_edges(node, self._next_agent(later), [*later, "finalize"])
        graph.add_edge("finalize", END)
        return graph.compile(name="record_workflow")

    @staticmethod
    def _route_violation(state: RecordState) -> str:
        """A named function: a lambda is an unnamed span in the trace."""
        return "monitoring" if state["sla_analysis"].violations else "skip_healthy"

    @staticmethod
    def _next_agent(candidates: list[str]):
        """Route to the next selected agent among candidates, else finalize.

        One ACTING agent per record (`one_agent_per_record`): once an agent has
        executed an action, the remaining selected agents are skipped, so two
        agents never change the same slice on one record (attribution stays
        clean). But an agent that only held or was rejected changed nothing, so
        the next selected agent still gets a turn: a holding escalation can no
        longer leave the record with no action taken. Agents are tried in
        AGENT_ORDER (Near-RT first), so the fast local control is attempted
        before the slower policy change.
        """

        def route(state: RecordState) -> str:
            decision = state["decision"]
            selected = (
                {i.agent for i in decision.selected_agents} if decision.action_required else set()
            )
            if setting("one_agent_per_record", True) and _executed(
                    state.get("agent_results") or {}):
                return "finalize"
            return next((a for a in candidates if a in selected), "finalize")

        return route

    # ------------------------------------------------------------------
    # Nodes
    # ------------------------------------------------------------------

    async def ingest(self, state: RecordState) -> dict[str, Any]:
        record = state["record"]
        analysis = MonitoringAgent.analyze_sla(record)
        persistence: dict[str, int] = {}
        outcomes: list[ActionOutcome] = []
        if self.memory is not None:
            # Base-station configuration (a new run of the cell clears its
            # memory) and per-slice violation persistence.
            await self.memory.observe(record)
            persistence = await self.memory.update_persistence(record, analysis.violations)
            # Closed loop: did the actions taken earlier on this slice fix it?
            # `seq` is the emulator step of the record.
            due = await self.memory.pop_due(record.cell_id, record.slice_id, state.get("seq", 0))
            outcomes = [verify(check, record, analysis) for check in due]
            for outcome in outcomes:
                logger.info("Verified %s (%s, taken at %s): %s", outcome.tool, outcome.agent,
                            outcome.rec, outcome.outcome)
            await self.memory.record_outcomes(record.cell_id, outcomes)
            if self.store is not None:
                for outcome in outcomes:
                    self.store.set_action_outcome(
                        run_id=self.run_id,
                        record_id=outcome.rec,
                        agent=outcome.agent,
                        index=outcome.i,
                        outcome=outcome.model_dump(mode="json"),
                    )
        if analysis.violations and self.store is not None:
            self.store.insert_record(
                run_id=self.run_id,
                record_id=record.record_id,
                seq=state.get("seq", 0),
                telemetry=record.model_dump(mode="json"),
                sla=analysis.model_dump(mode="json"),
                persistence=persistence,
            )
        return {
            "sla_analysis": analysis,
            "persistence": persistence,
            "slice_state": slice_state(record),
            "outcomes": outcomes,
        }

    async def skip_healthy(self, state: RecordState) -> dict[str, Any]:
        # The Monitoring Agent is not invoked; the slice history keeps the
        # record (recovery stays visible) and the run counts it.
        record = state["record"]
        if self.memory is not None:
            await self.memory.record_decision(
                record.cell_id, RecordEvent.of(record, state["sla_analysis"]), cell_level=False
            )
        if self.store is not None:
            self.store.count(run_id=self.run_id, counters={"rows_without_violation": 1})
        return {"outcome": "skipped"}

    async def monitoring_decision(self, state: RecordState) -> dict[str, Any]:
        decision = await self.monitoring.decide(
            state["record"], state["persistence"], state["sla_analysis"]
        )
        return {"decision": decision}

    def _ric_node(self, agent: AgentName):
        async def invoke(state: RecordState) -> dict[str, Any]:
            invocation = next(i for i in state["decision"].selected_agents if i.agent == agent)
            record = state["record"]
            context = trusted_context(state)
            # Read here, not at ingest: the Non-RT RIC must see what the
            # Near-RT RIC has just executed on this record.
            if self.memory is not None:
                context["active_controls"] = await self.memory.controls(
                    record.cell_id, record.slice_id
                )
                # The whole cell, not just this slice: the controls in force on
                # the other slices, so the agent sees its full footprint (e.g. a
                # URLLC policy that squeezes eMBB) and can correct it.
                context["cell_controls"] = await self.memory.cell_controls(record.cell_id)
            result = await self.monitoring.invoke_agent(invocation, record.record_id, context)
            if self.store is not None:
                self.store.count(
                    run_id=self.run_id, counters={f"ric_results.{agent}.{_status(result)}": 1}
                )
            return {"agent_results": {agent: result}}

        invoke.__name__ = agent
        return invoke

    async def finalize(self, state: RecordState) -> dict[str, Any]:
        decision = state["decision"]
        record = state["record"]
        # A record whose RIC agent errored is failed, never done: the loop did
        # not handle its violation.
        errored = [a for a, result in state["agent_results"].items() if _status(result) == "error"]
        if self.store is not None:
            counters = {"action_required": int(decision.action_required)}
            for invocation in decision.selected_agents:
                counters[f"agent_invocations.{invocation.agent}"] = 1
            if errored:
                self.store.fail_record(
                    run_id=self.run_id, record_id=record.record_id, seq=state.get("seq", 0),
                    telemetry=record.model_dump(mode="json"),
                    error={"type": "AgentError",
                           "message": f"RIC agent error: {', '.join(errored)} "
                                      "(details in agents.<name>.error)."},
                )
                counters["rows_failed"] = 1
            else:
                self.store.finish_record(run_id=self.run_id, record_id=record.record_id)
                counters["rows_processed"] = 1
            self.store.count(run_id=self.run_id, counters=counters)
        if errored:
            logger.error("Record %s failed: RIC agent error (%s)",
                         record.record_id, ", ".join(errored))
        return {"outcome": "failed" if errored else "done"}

    # ------------------------------------------------------------------

    async def run(self, record: TelemetryRecord, seq: int = 0) -> RecordState:
        """Run the graph for one record: one trace named after the record.

        The record's timing spans are collected here; every record (healthy,
        done or failed) gets a row in the steps series, and a processed
        record also gets its spans (records.timings).
        """
        state: RecordState = {}
        outcome = "failed"
        with collect() as sink, log_context(record_id=record.record_id, seq=seq,
                                            cell=record.cell_id, slice=record.slice_id):
            try:
                with span(RECORD, record.record_id, seq=seq, cell=record.cell_id,
                          slice=record.slice_id) as attrs:
                    state = await self.graph.ainvoke(
                        {"record": record, "seq": seq, "agent_results": {}},
                        config={
                            "run_name": f"record {record.record_id}",
                            "tags": [record.cell_id, record.slice_id],
                            "metadata": {
                                "run_id": self.run_id,
                                "record_id": record.record_id,
                                "seq": seq,
                                "cell_id": record.cell_id,
                                "slice_id": record.slice_id,
                            },
                        },
                    )
                    outcome = state.get("outcome", "done")
                    attrs["outcome"] = outcome
            finally:
                self._store_step(record, seq, state, outcome, sink)
        return state

    def _store_step(self, record: TelemetryRecord, seq: int, state: RecordState,
                    outcome: str, sink: SpanSink) -> None:
        if self.store is None:
            return
        analysis = state.get("sla_analysis") or MonitoringAgent.analyze_sla(record)
        ms = next((s.ms for s in sink.spans if s.kind == RECORD), None)
        try:
            self.store.insert_step(
                run_id=self.run_id, record_id=record.record_id, seq=seq,
                telemetry=record.model_dump(mode="json"), violations=list(analysis.violations),
                persistence=dict(state.get("persistence") or {}), outcome=outcome, ms=ms)
            if outcome == "done":
                self.store.set_timings(run_id=self.run_id, record_id=record.record_id,
                                       spans=sink.as_dicts())
        except Exception:
            # The results store must never fail a record.
            logger.exception("Could not store the step of %s", record.record_id)

    def draw_mermaid(self) -> str:
        """The workflow diagram, generated from the graph itself."""
        return self.graph.get_graph().draw_mermaid()
