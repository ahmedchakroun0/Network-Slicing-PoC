"""The RIC agents' action tools, loaded from their MCP server.

    async with role_tools("near_rt_ric") as tools:   # through LiteLLM
        agent = NearRTRICAgent(action_tools=tools, ...)

The MCP tools take only the arguments the RAN uses. The model sees a
slightly different schema:

  added    the REASONING_FIELDS, to justify each call for governance; they are
           stripped before the MCP call (the middleware has already moved them
           into the governance proposal);
  removed  the CONTEXT_BOUND_ARGS, which are not the model's choice: the
           middleware sets them from the invocation context before governance
           and the MCP call.

The agents reach the MCP servers through the LiteLLM gateway, at
{LITELLM_API_BASE}/{server}/mcp with the LiteLLM key. Each MCP tool becomes
a plain LangChain tool: the model sees it as a function tool, and the tool
call goes through RANAuthorizationMiddleware (governance) BEFORE the MCP
call is made. LiteLLM is only the MCP endpoint here: tools are never sent
to a completion as `{"type": "mcp"}`, which would let the gateway execute
them and skip governance.

LiteLLM prefixes tool names with their server ("near_rt-adjust_prb_allocation").
The LangChain tool keeps the registry name, which the middleware and the
audits use; the MCP call uses the name as listed. A listed tool the role does
not own is not offered to the agent (fail closed).
"""

from __future__ import annotations

import copy
import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import httpx2
from langchain_core.tools import StructuredTool, ToolException
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from ric_tools.registry import (
    CONTEXT_BOUND_ARGS,
    MCP_SERVER_OF,
    READ_TOOLS,
    REASONING_FIELDS,
    TOOL_OWNERS,
    AgentRole,
)
from src.observability.timing import TRANSPORT, span

logger = logging.getLogger(__name__)

# Same default as LiteLLM's MCP_TOOL_PREFIX_SEPARATOR.
PREFIX_SEPARATOR = os.environ.get("MCP_TOOL_PREFIX_SEPARATOR", "-")


def registry_name(listed: str, server: str) -> str:
    """The registry name of a tool listed by the gateway (prefix removed)."""
    prefix = f"{server}{PREFIX_SEPARATOR}"
    return listed.removeprefix(prefix)


# What the model sees of the justification fields (not sent to the MCP server).
REASONING_SCHEMA: dict[str, dict[str, Any]] = {
    "rationale": {
        "type": "string",
        "description": (
            "Why this tool and these exact values: quote measured and budget of the violated KPIs."
        ),
    },
    "expected_effect": {"type": "string", "description": "Which KPI should improve, and how."},
    "confidence": {
        "type": "number",
        "minimum": 0,
        "maximum": 1,
        "description": "Your confidence that the action fixes the violation.",
    },
    "evidence_sources": {
        "type": "array",
        "items": {"type": "string"},
        "description": "The knowledge snippets and context facts you used.",
    },
}
REQUIRED_REASONING = ("rationale", "expected_effect", "confidence")
assert set(REASONING_SCHEMA) == set(REASONING_FIELDS)


def model_schema(input_schema: dict[str, Any]) -> dict[str, Any]:
    """The tool's MCP input schema without the arguments the system binds,
    plus the justification fields."""
    schema = copy.deepcopy(input_schema)
    properties = schema.setdefault("properties", {})
    for name in CONTEXT_BOUND_ARGS:
        properties.pop(name, None)
    properties.update(copy.deepcopy(REASONING_SCHEMA))
    required = [r for r in schema.get("required", []) if r not in CONTEXT_BOUND_ARGS]
    schema["required"] = [*required, *REQUIRED_REASONING]
    return schema


def _result_text(result: Any) -> str:
    return "\n".join(getattr(block, "text", "") for block in result.content or [])


def _wrap(client: Client, listed: Any, name: str, *, read: bool = False) -> StructuredTool:
    async def call(**arguments: Any) -> str:
        # Action tools carry justification fields the model fills and the server
        # never sees; a read tool has none to strip.
        action = (arguments if read
                  else {k: v for k, v in arguments.items() if k not in REASONING_FIELDS})
        with span(TRANSPORT, "mcp", tool=name):
            result = await client.call_tool(listed.name, action)
        text = _result_text(result)
        if result.is_error:
            raise ToolException(text or f"{name} failed")
        if result.structured_content is not None:
            return json.dumps(result.structured_content)
        return text

    return StructuredTool(
        name=name,
        description=listed.description or "",
        args_schema=listed.input_schema if read else model_schema(listed.input_schema),
        coroutine=call,
    )


async def load_tools(client: Client, role: AgentRole) -> list[StructuredTool]:
    """The role's action tools listed by an open MCP client."""
    server = MCP_SERVER_OF[role]
    owned = TOOL_OWNERS[role]
    tools = []
    for listed in (await client.list_tools()).tools:
        name = registry_name(listed.name, server)
        if name not in owned and name not in READ_TOOLS:
            logger.warning(
                "MCP server %s lists %r, which %s does not own: not offered.",
                server,
                listed.name,
                role,
            )
            continue
        # Read tools (the what-if planner) take no justification fields and are
        # not gated: wrap them plainly, as a read, not an action.
        tools.append(_wrap(client, listed, name, read=name in READ_TOOLS))
    missing = owned - {t.name for t in tools}
    if missing:
        logger.warning("MCP server %s does not list %s for %s.", server, sorted(missing), role)
    return tools


@asynccontextmanager
async def role_tools(
    role: AgentRole,
    *,
    client: Client | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_s: float = 30.0,
) -> AsyncIterator[list[StructuredTool]]:
    """Open the role's MCP server through LiteLLM (or use an open `client`,
    e.g. an in-process one in tests) and yield its action tools."""
    async with AsyncExitStack() as stack:
        if client is None:
            base = (base_url or os.environ["LITELLM_API_BASE"]).rstrip("/")
            key = api_key or os.environ["LITELLM_API_KEY"]
            url = f"{base}/{MCP_SERVER_OF[role]}/mcp"
            http = await stack.enter_async_context(
                httpx2.AsyncClient(headers={"Authorization": f"Bearer {key}"}, timeout=timeout_s)
            )
            client = await stack.enter_async_context(
                Client(streamable_http_client(url, http_client=http))
            )
        yield await load_tools(client, role)
