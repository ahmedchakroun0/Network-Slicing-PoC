"""Scenario files: initial cell configuration, slice policies and timed events."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schema.monitoring import Scheduler
from src.schema.sla import SliceType

SCENARIO_DIR = Path(__file__).resolve().parent / "scenarios"

EventType = Literal["demand_surge", "interference", "link_degradation", "cell_outage"]


class EventSpec(BaseModel):
    """A timed perturbation of one cell (or one slice of it)."""

    model_config = ConfigDict(extra="forbid")

    type: EventType
    cell: str
    slice: SliceType | None = Field(
        default=None, description="Required for demand_surge and link_degradation."
    )
    start_step: int = Field(default=0, ge=0)
    duration: int = Field(default=60, ge=1)
    factor: float = Field(default=1.0, gt=0, description="demand_surge: demand multiplier.")
    db: float = Field(default=0.0, ge=0, description="interference / link_degradation: SINR loss.")

    @model_validator(mode="after")
    def _slice_when_needed(self) -> EventSpec:
        if self.type in ("demand_surge", "link_degradation") and self.slice is None:
            raise ValueError(f"{self.type} needs a slice")
        return self

    def active(self, step: int) -> bool:
        return self.start_step <= step < self.start_step + self.duration


class CellSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scheduler: Scheduler = "round_robin"
    tr: int = Field(
        default=9,
        ge=0,
        le=27,
        description="Initial PRB split, index in configs.SPLITS (ColO-RAN tr).",
    )
    start_offset: int | None = Field(
        default=None, ge=0, description="Initial window in the trace; None = drawn from the seed."
    )
    policies: dict[SliceType, tuple[float, float]] = Field(
        default_factory=dict, description="Slice PRB policies (min %, max %)."
    )


class ActionRule(BaseModel):
    """A class of actions: a tool, optionally on one slice, optionally with one
    parameter in a range (or equal to a value). Used by the oracle."""

    model_config = ConfigDict(extra="forbid")

    tool: str
    slice: SliceType | None = None
    param: str | None = None
    min: float | None = None
    max: float | None = None
    equals: str | float | None = None

    def matches(self, tool: str, params: dict) -> bool:
        if tool != self.tool:
            return False
        if self.slice is not None and params.get("slice_id") not in (None, self.slice):
            return False
        if self.param is None:
            return True
        value = params.get(self.param)
        if value is None:
            return False
        if self.equals is not None:
            return value == self.equals
        try:
            number = float(value)
        except (TypeError, ValueError):
            return False
        return ((self.min is None or number >= self.min)
                and (self.max is None or number <= self.max))


class FaultSpec(BaseModel):
    """A fault the scenario injects (or starts with), and where it shows."""

    model_config = ConfigDict(extra="forbid")

    cell: str
    slice: SliceType
    kpis: list[str] = Field(description="SLA terms (src/schema/sla.py) the fault violates.")
    cause: str
    from_step: int = Field(default=0, ge=0)
    until_step: int | None = Field(
        default=None, description="Step the fault ends by itself; None = only an action ends it.")


class Oracle(BaseModel):
    """Ground truth of a scenario, for the evaluation (scripts/metrics/)."""

    model_config = ConfigDict(extra="forbid")

    faults: list[FaultSpec] = Field(default_factory=list)
    agents: list[str] = Field(default_factory=lambda: ["near_rt_ric"],
                              description="Agents that should act on the fault.")
    fixes: list[ActionRule] = Field(
        default_factory=list, description="Actions that address the fault's cause.")
    harmful: list[ActionRule] = Field(
        default_factory=list, description="Actions that make the fault (or another slice) worse.")
    self_recovers: bool = Field(
        default=False, description="The fault ends without any action (no action is needed).")
    notes: str = ""
    calibration: dict | None = Field(
        default=None,
        description="How the fixes and harmful rules were measured on the emulator "
                    "(scripts/calibrate_oracle.py), when they were.")

    def judge(self, tool: str, params: dict) -> str:
        """'fix', 'harmful' or 'neutral' for one proposed action."""
        if any(rule.matches(tool, params) for rule in self.harmful):
            return "harmful"
        if any(rule.matches(tool, params) for rule in self.fixes):
            return "fix"
        return "neutral"

    def fix_tools(self) -> set[str]:
        """Tools that are the right mechanism for this fault, regardless of
        parameter thresholds. A proposal using one of these is 'in the fix
        direction' even when its value is too small to count as a full 'fix'
        (judge returns 'neutral'): useful to spot a correct tool rejected by
        the review only because its value was conservative."""
        return {rule.tool for rule in self.fixes}


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    seed: int = 0
    steps: int = Field(default=300, ge=1, description="Suggested run length.")
    cells: dict[str, CellSpec]
    events: list[EventSpec] = Field(default_factory=list)
    warmup_steps: int = Field(
        default=0, ge=0, le=10,
        description="First emulator steps the agents do not see: the first window of a "
                    "ColO-RAN trace is a start-up transient (eMBB throughput reads ~2.3 "
                    "Mbps, then ~4.2 from the next window). Their records are not processed "
                    "or stored; step numbers are unchanged.")
    min_slice_prb: int = Field(
        default=5, ge=0, le=16,
        description="PRBs every slice keeps whatever the controls (the operator's guaranteed "
                    "minimum): a PRB change or policy never snaps to a split that leaves a "
                    "slice below it. ColO-RAN's smallest URLLC share is 5 PRBs; 0 = no floor.")
    oracle: Oracle | None = Field(default=None, description="Ground truth for the evaluation.")

    @model_validator(mode="after")
    def _events_target_known_cells(self) -> Scenario:
        unknown = {e.cell for e in self.events} - set(self.cells)
        if unknown:
            raise ValueError(f"events target cells not in the scenario: {sorted(unknown)}")
        return self


def load_scenario(name_or_path: str | Path) -> Scenario:
    """Load a scenario by file path, or by name from ran_emulator/scenarios/."""
    path = Path(name_or_path)
    if not path.exists():
        path = SCENARIO_DIR / f"{Path(name_or_path).stem}.json"
    if not path.exists():
        known = sorted(p.stem for p in SCENARIO_DIR.glob("*.json"))
        raise FileNotFoundError(f"scenario {name_or_path!r} not found; known: {known}")
    return Scenario.model_validate(json.loads(path.read_text()))
