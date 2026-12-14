"""Run settings: the mechanisms an experiment can switch, in one object.

A run (scripts/run_loop.py, scripts/run_experiment.py) binds its settings
with `use_settings()`; the components read them at call time with
`active_settings()`, so one process can run several variants one after the
other. Outside a run (unit tests, scripts/gate_latency.py) nothing is bound
and each component keeps its module defaults, which come from the same
environment variables as before.

    settings = RunSettings(governance_llm_review=False)
    with use_settings(settings):
        await run_loop(...)
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name) or default)


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name) or default)


class RunSettings(BaseModel):
    """Everything an experiment variant may change. Defaults = today's behaviour."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # How the agents reach each other: all in this process, or each one its own
    # service (a2a_agents/), which receives these settings with every call.
    transport: Literal["inprocess", "a2a"] = "inprocess"

    # Governance
    governance_llm_review: bool = Field(
        default=True, description="Stage 5: the LLM review of each protected call.")
    governance_llm_timeout_s: float = Field(
        default_factory=lambda: _env_float("GOVERNANCE_LLM_TIMEOUT_S", 180.0))
    max_protected_calls: int = Field(
        default_factory=lambda: _env_int("MAX_PROTECTED_CALLS_PER_INVOCATION", 20), ge=1,
        description="Protected calls allowed per RIC invocation.")
    max_tool_calls: int = Field(
        default_factory=lambda: _env_int("MAX_TOOL_CALLS_PER_INVOCATION", 4), ge=1,
        description="Total tool calls a RIC agent may make in one invocation, reads "
                    "(what-if simulate, knowledge) and executed actions together: the agent "
                    "runs them one at a time, sees each result, then decides the next, and "
                    "stops when the budget is spent.")
    max_executed_per_invocation: int = Field(
        default_factory=lambda: _env_int("MAX_EXECUTED_PER_INVOCATION", 4), ge=1,
        description="Actions executed per RIC invocation (a subset of max_tool_calls; one "
                    "change per resource). Their effect shows only on the next record, so "
                    "after the limit the agent stops and reports.")
    one_agent_per_record: bool = Field(
        default=True,
        description="When the Monitoring Agent escalates a persistent violation to the "
                    "Non-RT RIC, only the Non-RT RIC acts on that record (the Near-RT RIC is "
                    "skipped), so every recovery is attributable to one agent's action.")

    # Agents
    working_memory: bool = Field(
        default=True, description="Redis working memory (persistence, history, verification).")
    memory_max_records: int = Field(
        default_factory=lambda: _env_int("MEMORY_MAX_RECORDS", 30), ge=1)
    knowledge_search: bool = Field(
        default=False, description="Offer the search_ran_knowledge tool to the RIC agents. "
                                   "Disabled by default: the keyword-overlap retrieval was not "
                                   "good enough to ground the agents' reasoning.")
    ric_controller: Literal["llm", "heuristic"] = Field(
        default="llm",
        description="How the RIC agents decide actions: 'llm' (the agentic model) or "
                    "'heuristic' (a rule-based classical baseline, agents/heuristic_ric.py). "
                    "Everything else (Monitoring routing, governance, tools, metrics) is "
                    "unchanged, so the two are directly comparable.")
    forced_tool_calls: bool = Field(
        default=True, description="When the model answers without an action tool call, "
                                  "the middleware obtains one with structured output.")

    # Model (served by the LiteLLM gateway under this name) and its sampling
    model: str | None = Field(default_factory=lambda: os.getenv("MODEL_NAME") or None)
    # A distinct model for the governance LLM review breaks the self-consistency
    # bias of a model judging reasoning written by the same model. None = the
    # same model as the agents (today's behaviour).
    governance_review_model: str | None = Field(
        default_factory=lambda: os.getenv("GOVERNANCE_REVIEW_MODEL") or None,
        description="Gateway alias of the model that runs the governance LLM review "
                    "(stage 5). None reuses the agents' model.")
    governance_review_max_output_tokens: int = Field(
        default_factory=lambda: _env_int("GOVERNANCE_REVIEW_MAX_OUTPUT_TOKENS", 512), ge=256,
        description="Output tokens of one governance review. A verdict is short; the low cap "
                    "ends a runaway review early. Raise it for a reasoning reviewer model, "
                    "whose reasoning counts as output.")
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int = Field(
        default_factory=lambda: _env_int("LLM_MAX_OUTPUT_TOKENS", 8192), ge=256,
        description="Output tokens per model call (reasoning included). Stops a runaway "
                    "generation (a free model once wrote 65k tokens for 320 s); a normal "
                    "answer is 1-4k.")

    def overrides(self) -> dict[str, Any]:
        """The fields that differ from the defaults (a variant's signature)."""
        default = RunSettings()
        return {k: v for k, v in self.model_dump().items() if getattr(default, k) != v}


_ACTIVE: ContextVar[RunSettings | None] = ContextVar("run_settings", default=None)


def active_settings() -> RunSettings | None:
    """The settings bound by the current run, or None outside a run."""
    return _ACTIVE.get()


@contextlib.contextmanager
def use_settings(settings: RunSettings) -> Iterator[RunSettings]:
    token = _ACTIVE.set(settings)
    try:
        yield settings
    finally:
        _ACTIVE.reset(token)


def setting(name: str, default: Any) -> Any:
    """The bound run's value of `name`, else `default` (the module's own)."""
    settings = _ACTIVE.get()
    return getattr(settings, name) if settings is not None else default


def parse_override(text: str) -> tuple[str, Any]:
    """`key=value` from the command line, typed by the RunSettings field."""
    key, sep, raw = text.partition("=")
    if not sep or key not in RunSettings.model_fields:
        raise ValueError(f"expected key=value with key in {sorted(RunSettings.model_fields)}")
    value: Any = raw
    if raw.lower() in {"true", "false"}:
        value = raw.lower() == "true"
    else:
        for cast in (int, float):
            try:
                value = cast(raw)
                break
            except ValueError:
                continue
    return key, value


def load_settings(path: str | None = None, overrides: list[str] | None = None,
                  base: dict[str, Any] | None = None) -> RunSettings:
    """Settings from a YAML file (its `settings:` mapping, or the whole file),
    then `base`, then `key=value` overrides; unknown keys are rejected."""
    values: dict[str, Any] = {}
    if path:
        import yaml

        with open(path, encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        values.update(data.get("settings", data) if isinstance(data, dict) else {})
    values.update(base or {})
    for text in overrides or []:
        key, value = parse_override(text)
        values[key] = value
    return RunSettings(**values)
