"""Logging for every entry point: one setup, context on every line, JSON lines on demand.

    configure_logging("run_loop", "INFO", json_file=True)
    with log_context(run_id=run_id, variant="no_review"):
        ...                                  # every log line carries these fields

Context fields (set where they become known): run_id, experiment, variant,
scenario (runner); record_id, seq, cell, slice (record workflow); agent (RIC
invocation); tool (protected call). The console shows them compactly; the
JSON file (logs/<service>.jsonl) has one object per event, for analysis.

Level policy:
    ERROR    a failure (agent crash, store error, run stopped)
    WARNING  forced tool call, no action, fail-closed decision, routing fallback
    INFO     one line per decision, protected call (outcome, stage, ms),
             verified outcome, and run start/end with the settings
    DEBUG    governance stage detail, prompt sizes, emulator calls
"""

from __future__ import annotations

import contextlib
import json
import logging
import sys
import warnings
from collections.abc import Iterator
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_CONTEXT: ContextVar[dict[str, Any] | None] = ContextVar("log_context", default=None)
CONTEXT_ORDER = ("experiment", "variant", "run_id", "scenario", "seq", "record_id", "cell",
                 "slice", "agent", "tool")
QUIET = ("httpx", "httpx2", "httpcore", "LiteLLM", "LiteLLM Router", "LiteLLM Proxy", "litellm",
         "mcp", "urllib3", "openai", "langsmith")
_HANDLER_TAG = "_network_slicing_handler"


@contextlib.contextmanager
def log_context(**fields: Any) -> Iterator[None]:
    """Add fields to every log line emitted inside the block (None values ignored)."""
    token = _CONTEXT.set({**(_CONTEXT.get() or {}),
                          **{k: v for k, v in fields.items() if v is not None}})
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def current_context() -> dict[str, Any]:
    return dict(_CONTEXT.get() or {})


class ContextFilter(logging.Filter):
    def __init__(self, service: str) -> None:
        super().__init__()
        self.service = service

    def filter(self, record: logging.LogRecord) -> bool:
        context = _CONTEXT.get() or {}
        record.service = self.service
        record.context = context
        record.context_text = " ".join(
            f"{key}={context[key]}" for key in CONTEXT_ORDER if key in context)
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        event = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname, "service": getattr(record, "service", None),
            "logger": record.name, "message": record.getMessage(),
            **getattr(record, "context", {}),
        }
        if record.exc_info:
            event["exception"] = self.formatException(record.exc_info)
        return json.dumps(event, default=str)


def configure_logging(service: str, level: str | int = "INFO", *, json_file: bool | Path = False,
                      log_dir: Path = Path("logs")) -> Path | None:
    """Console (human) and, optionally, JSON-lines logging for one process.
    Returns the JSON log path, if any. Calling it again replaces the handlers."""
    root = logging.getLogger()
    for handler in [h for h in root.handlers if getattr(h, _HANDLER_TAG, False)]:
        root.removeHandler(handler)
    root.setLevel(level if isinstance(level, int) else level.upper())
    context = ContextFilter(service)

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s [%(context_text)s] %(message)s"))
    console.addFilter(context)
    setattr(console, _HANDLER_TAG, True)
    root.addHandler(console)

    path = None
    if json_file:
        path = json_file if isinstance(json_file, Path) else log_dir / f"{service}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        jsonl = logging.FileHandler(path, encoding="utf-8")
        jsonl.setFormatter(JsonFormatter())
        jsonl.addFilter(context)
        setattr(jsonl, _HANDLER_TAG, True)
        root.addHandler(jsonl)

    for name in QUIET:
        logging.getLogger(name).setLevel(logging.WARNING)
    # LangChain serializes model results whose usage carries reasoning-token
    # details; Pydantic warns about the type on every call. Harmless noise.
    warnings.filterwarnings("ignore", message="Pydantic serializer warnings",
                            category=UserWarning)
    return path
