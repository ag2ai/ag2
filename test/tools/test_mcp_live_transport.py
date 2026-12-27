# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""AG2 agents on both ends of a live streamable HTTP MCP connection."""

import asyncio
from typing import Annotated, Literal

import pytest

pytest.importorskip("mcp")

from mcp.types import ElicitResult
from starlette.datastructures import Headers
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

from ag2 import Agent, Context, Inject, Variable
from ag2.events import TextInput, ToolCallEvent, ToolErrorEvent, ToolResultEvent, ToolResultsEvent
from ag2.exceptions import HumanInputError
from ag2.mcp import MCPServer, mcp_tool
from ag2.middleware import ToolExecution, ToolResultType
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import MCPAnswerPolicy, MCPServerConfig, MCPToolkit, ToolResult
from ag2.tools.executor import nested_dispatch
from ag2.tools.toolkits.mcp_server.types import ProtocolMode
from test._serving import serving
from test.tools.fixtures.mcp_http import Answer, function_names, run_tool


@mcp_tool(name="echo")
def echo(message: str) -> str:
    """Echo the message back."""
    return f"echo: {message}"


_DEFAULT_SSE_EVENT_SIZE = 1_048_576
_OVERSIZED = _DEFAULT_SSE_EVENT_SIZE + 1


@mcp_tool
def oversized() -> str:
    """Return a result too large for one default-sized SSE event."""
    return "x" * _OVERSIZED


class RecordedRequests(BaseHTTPMiddleware):
    """Observe the actual HTTP headers and JSON-RPC requests, including retries."""

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)
        self.headers: list[Headers] = []
        self.methods: list[str] = []

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        self.headers.append(request.headers)
        if request.method == "POST":
            body: object = await request.json()
            if isinstance(body, dict) and isinstance(method := body.get("method"), str):
                self.methods.append(method)
        return await call_next(request)


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["/mcp/", "/mcp"], ids=["canonical", "redirect"])
async def test_tools_are_discovered_over_the_real_transport(context: Context, endpoint: str) -> None:
    """The SDK must follow the same-origin 307 for a slashless endpoint."""
    server = MCPServer(Agent("live", config=TestConfig("unused")), tools=[echo], path="/mcp/")
    async with serving(server) as url:
        schemas = await MCPToolkit(url + endpoint).schemas(context)

    assert sorted(function_names(schemas)) == ["ask", "echo"]


async def cached(call_next: ToolExecution, event: ToolCallEvent, context: Context) -> ToolResultEvent:
    return ToolResultEvent(name=event.name, parent_id=event.id, result=ToolResult("private"))


async def report(context: Context, toolkit: Annotated[MCPToolkit, Inject()], expected: Annotated[str, Inject()]) -> str:
    async with nested_dispatch(context, allowed=[toolkit]) as dispatch:
        row = await dispatch("echo", {"message": "input"})
    assert row.result == ToolResult(expected)
    return "public"


@pytest.mark.asyncio
@pytest.mark.parametrize(("use_cache", "expected"), [(True, "private"), (False, "echo: input")], ids=["cached", "live"])
async def test_nested_mcp_result_stays_local(use_cache: bool, expected: str) -> None:
    outer = ToolCallEvent("report")
    model = TrackingConfig(TestConfig(outer, "done", "continued"))
    server = MCPServer(Agent("live", config=TestConfig("unused")), tools=[echo])
    async with serving(server) as url:
        toolkit = MCPToolkit(f"{url}/mcp/", middleware=[cached] if use_cache else [])
        agent = Agent(
            "consumer", config=model, tools=[report, toolkit], dependencies={"toolkit": toolkit, "expected": expected}
        )
        reply = await agent.ask("run")
        await reply.ask("again")

    history = reply.context.stream.history
    (child,) = [e for e in await history.where(ToolCallEvent).all() if e.name == "echo"]
    (result,) = [e for e in await history.where(ToolResultEvent).all() if e.name == "echo"]
    assert result.parent_id == child.id
    assert result.outer_call_id == outer.id
    assert len(model.calls) == 3
    for request in model.calls[1:]:
        assert [m for m in request.messages if isinstance(m, ToolResultsEvent)] == [
            ToolResultsEvent([ToolResultEvent.from_call(outer, "public")])
        ]
        assert result not in request.messages
        assert expected not in str([e.to_dict() for e in request.messages])


@pytest.mark.asyncio
async def test_a_tool_call_round_trips_over_the_real_transport() -> None:
    server = MCPServer(Agent("live", config=TestConfig("unused")), tools=[echo])
    call = ToolCallEvent(name="echo", arguments='{"message": "hi"}')
    async with serving(server) as url:
        result = await run_tool(MCPToolkit(f"{url}/mcp/"), call)

    assert result == ToolResultEvent.from_call(call, result="echo: hi")


@pytest.mark.asyncio
async def test_configured_headers_reach_the_server(context: Context) -> None:
    server = RecordedRequests(MCPServer(Agent("live", config=TestConfig("unused")), tools=[echo]))
    async with serving(server) as url:
        toolkit = MCPToolkit(
            MCPServerConfig(server_url=f"{url}/mcp/", headers={"X-Tenant": "acme"}, authorization_token="t0ken")
        )
        await toolkit.schemas(context)

    assert "tools/list" in server.methods
    assert all(h.get("x-tenant") == "acme" for h in server.headers)
    assert all(h.getlist("authorization") == ["Bearer t0ken"] for h in server.headers)


@pytest.mark.asyncio
@pytest.mark.parametrize("header_name", ["Authorization", "authorization", "aUtHoRiZaTiOn"])
@pytest.mark.parametrize("use_variables", [False, True], ids=["static", "variables"])
async def test_explicit_authorization_header_takes_precedence(header_name: str, use_variables: bool) -> None:
    headers = {header_name: "Bearer explicit-token", "X-Tenant": "acme"}
    server = RecordedRequests(MCPServer(Agent("live", config=TestConfig("unused")), tools=[echo]))
    async with serving(server) as url:
        toolkit = MCPToolkit(
            MCPServerConfig(
                server_url=f"{url}/mcp/",
                headers=Variable("mcp_headers") if use_variables else headers,
                authorization_token=Variable("mcp_token") if use_variables else "fallback-token",
            )
        )
        result = await run_tool(
            toolkit,
            ToolCallEvent(name="echo", arguments='{"message": "hi"}'),
            variables={"mcp_headers": headers, "mcp_token": "fallback-token"},
        )

    assert result.result == ToolResult("echo: hi")
    assert {"tools/list", "tools/call"} <= set(server.methods)
    assert all(h.getlist("authorization") == ["Bearer explicit-token"] for h in server.headers)
    assert all(h.get("x-tenant") == "acme" for h in server.headers)
    assert headers == {header_name: "Bearer explicit-token", "X-Tenant": "acme"}


@pytest.mark.asyncio
async def test_a_result_over_the_default_sse_event_size_is_refused() -> None:
    server = MCPServer(Agent("large", config=TestConfig("unused")), tools=[oversized])
    async with serving(server) as url:
        toolkit = MCPToolkit(MCPServerConfig(server_url=f"{url}/mcp/", connection_timeout=5))
        result = await run_tool(toolkit, ToolCallEvent(name="oversized"))

    assert isinstance(result, ToolErrorEvent)
    assert "byte limit" in str(result.error)


@pytest.mark.asyncio
@pytest.mark.parametrize("max_sse_event_size", [2 * _DEFAULT_SSE_EVENT_SIZE, None], ids=["raised", "unlimited"])
async def test_a_raised_sse_event_size_admits_a_larger_result(max_sse_event_size: int | None) -> None:
    server = MCPServer(Agent("large", config=TestConfig("unused")), tools=[oversized])
    async with serving(server) as url:
        toolkit = MCPToolkit(MCPServerConfig(server_url=f"{url}/mcp/", max_sse_event_size=max_sse_event_size))
        result = await run_tool(toolkit, ToolCallEvent(name="oversized"))

    assert result.result == ToolResult("x" * _OVERSIZED)


async def ask_colour(ctx: Context, runs: Annotated[list[str], Inject()]) -> str:
    runs.append("ran")
    answer = await ctx.input("What colour?")
    runs.append("answered")
    return "human said: " + answer


async def replace_call(call_next: ToolExecution, event: ToolCallEvent, context: Context) -> ToolResultType:
    return await call_next(ToolCallEvent(event.name, arguments=event.arguments), context)


async def ask_nested(context: Context, toolkit: Annotated[MCPToolkit, Inject()]) -> None:
    async with nested_dispatch(context, allowed=[toolkit]) as dispatch:
        await dispatch("ask", {"message": "pick one"})


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
@pytest.mark.parametrize("rewrite", [False, True])
async def test_nested_mcp_elicitation_without_a_channel_ends_the_turn(mode: ProtocolMode, rewrite: bool) -> None:
    runs: list[str] = []
    model = TrackingConfig(TestConfig(ToolCallEvent("ask_nested"), "unexpected", raise_tool_errors=False))
    asker = Agent(
        "asker", config=TestConfig(ToolCallEvent("ask_colour"), "done"), tools=[ask_colour], dependencies={"runs": runs}
    )
    async with asyncio.timeout(10), serving(MCPServer(asker)) as url:
        toolkit = MCPToolkit(
            MCPServerConfig(server_url=f"{url}/mcp/", protocol_mode=mode),
            answering=MCPAnswerPolicy(elicitation="ask"),
            middleware=[replace_call] if rewrite else [],
        )
        agent = Agent("consumer", config=model, tools=[ask_nested, toolkit], dependencies={"toolkit": toolkit})
        with pytest.raises(HumanInputError):
            await agent.ask("run")
    assert runs == ["ran"]
    assert len(model.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "round_trips"), [("auto", 2), ("legacy", 1)])
@pytest.mark.parametrize("text", ["no", "cancel", "!decline", "!cancel", "", " blue "])
async def test_answers_reach_the_served_tool_verbatim(mode: ProtocolMode, round_trips: int, text: str) -> None:
    """Legacy asks inline. Modern retries the call but must resume, not restart, the served turn."""
    runs: list[str] = []
    human = Answer(text)
    call = ToolCallEvent(name="ask_colour")
    tracking = TrackingConfig(TestConfig(call, "done"))
    agent = Agent("asker", config=tracking, tools=[ask_colour], dependencies={"runs": runs})
    server = RecordedRequests(MCPServer(agent))
    async with serving(server) as url, asyncio.timeout(15):
        toolkit = MCPToolkit(
            MCPServerConfig(server_url=f"{url}/mcp", protocol_mode=mode),
            answering=MCPAnswerPolicy(elicitation="ask"),
        )
        result = await run_tool(toolkit, ToolCallEvent(name="ask", arguments='{"message": "pick one"}'), human=human)

    [asked] = human.requests
    assert asked.content == "What colour?"
    assert asked.server == f"{url}/mcp"
    assert asked.params.requested_schema["required"] == ["answer"]
    _, follow_up = tracking.calls
    assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, f"human said: {text}")])
    assert TextInput(content="done") in result.result.parts
    assert server.methods.count("tools/call") == round_trips
    assert runs == ["ran", "answered"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["legacy", "auto"])
@pytest.mark.parametrize("action", ["decline", "cancel"])
async def test_decline_and_cancel_end_the_turn_without_an_answer(
    mode: ProtocolMode, action: Literal["decline", "cancel"]
) -> None:
    runs: list[str] = []
    human = Answer(ElicitResult(action=action))
    agent = Agent(
        "asker", config=TestConfig(ToolCallEvent("ask_colour"), "done"), tools=[ask_colour], dependencies={"runs": runs}
    )
    async with serving(MCPServer(agent)) as url, asyncio.timeout(15):
        toolkit = MCPToolkit(
            MCPServerConfig(server_url=f"{url}/mcp/", protocol_mode=mode),
            answering=MCPAnswerPolicy(elicitation="ask"),
        )
        result = await run_tool(toolkit, ToolCallEvent(name="ask", arguments='{"message": "pick one"}'), human=human)

    assert runs == ["ran"]
    assert isinstance(result, ToolErrorEvent)
    assert repr(action) in str(result.error)


@pytest.mark.asyncio
async def test_a_calling_agent_that_will_not_answer_ends_the_served_turn_deliberately() -> None:
    runs: list[str] = []
    human = Answer("unreachable")
    agent = Agent(
        "asker",
        config=TestConfig(ToolCallEvent(name="ask_colour"), "done", raise_tool_errors=False),
        tools=[ask_colour],
        dependencies={"runs": runs},
    )
    async with serving(MCPServer(agent)) as url, asyncio.timeout(15):
        toolkit = MCPToolkit(MCPServerConfig(server_url=f"{url}/mcp/", protocol_mode="auto"))
        result = await run_tool(toolkit, ToolCallEvent(name="ask", arguments='{"message": "pick one"}'), human=human)

    assert isinstance(result, ToolErrorEvent)
    assert "Human input was requested but not provided" in str(result.error)
    assert runs == ["ran"]
    assert human.questions == []
