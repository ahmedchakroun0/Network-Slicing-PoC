"""The run's settings across processes.

A run binds one RunSettings in the process that drives it. Each A2A or
governance request carries them, and the service binds them while it serves the
request, so an experiment variant applies to every agent.
"""

from __future__ import annotations

import contextlib
import copy
from collections.abc import Iterator
from typing import Any

from src.core.settings import RunSettings, active_settings, use_settings
from src.memory.working_memory import RedisWorkingMemory


def outgoing() -> dict[str, Any]:
    """The payload entry that carries the bound settings, if any."""
    settings = active_settings()
    return {"settings": settings.model_dump(mode="json")} if settings is not None else {}


@contextlib.contextmanager
def bound(values: dict[str, Any] | None) -> Iterator[RunSettings | None]:
    """Bind the settings received from the caller while serving its request."""
    if values is None:
        yield None
        return
    with use_settings(RunSettings(**values)) as settings:
        yield settings


def memory_for(memory: RedisWorkingMemory | None,
               settings: RunSettings | None) -> RedisWorkingMemory | None:
    """The service's working memory as this run configures it."""
    if memory is None or settings is None:
        return memory
    if not settings.working_memory:
        return None
    configured = copy.copy(memory)
    configured.max_events = settings.memory_max_records
    return configured
