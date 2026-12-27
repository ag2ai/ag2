# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""``MCPToolkit`` against a live HTTP MCP server, through its real session construction.

The rest of ``test/tools/test_mcp.py`` substitutes ``_mcp_session`` for a fake,
which is right for tool proxying and content mapping but leaves the transport
itself — the client, the handshake, the wire — untouched. This module is the one
place that exercises it, so a change to how the streamable-HTTP session is built
cannot ship unexercised.

Lives apart from ``test_mcp.py`` because serving on a real socket needs
``uvicorn``, which ships with ``ag2[acp]`` and not ``ag2[mcp]``; the skip guard
carried by :mod:`test._serving` would otherwise take the fake-session tests
down with it.

It is also the only place an AG2 agent asks and another AG2 agent answers.
Everything else tests one side against a double, so a wire-level disagreement
between the two halves — a state token round-tripped wrongly, an answer keyed to
the wrong question, a capability advertised in one shape and read in another —
survives both suites and fails only here.
"""

import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import Any, Literal

import pytest

pytest.importorskip("mcp")

from starlette.datastructures import Headers

from ag2 import Agent, Context, ToolResult, Variable, tool
from ag2.events import (
    HumanInputRequest,
    HumanMessage,
    TextInput,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.exceptions import HumanInputError
from ag2.mcp import MCPServer, mcp_tool
from ag2.middleware import ToolExecution, ToolResultType
from ag2.stream import MemoryStream
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import MCPAnswerPolicy, MCPServerConfig, MCPToolkit
from ag2.tools.executor import nested_dispatch
from test._serving import serving


@mcp_tool
def echo(message: str) -> str:
    """Echo the message back."""
    return f"echo: {message}"


# ``MCPServerConfig.max_sse_event_size``'s default; a result one byte past it
# arrives as a single event that overflows the cap.
_DEFAULT_SSE_EVENT_SIZE = 1_048_576
_OVERSIZED = _DEFAULT_SSE_EVENT_SIZE + 1


@mcp_tool
def oversized() -> str:
    """Return a result too large for one default-sized SSE event."""
    return "x" * _OVERSIZED


@asynccontextmanager
async def _live_mcp_server(
    headers_seen: list[Headers] | None = None,
) -> AsyncGenerator[str]:
    """Serve an AG2 ``MCPServer`` on a loopback port, yielding the MCP endpoint URL.

    The URL carries the canonical trailing slash. ``test_a_slashless_url_still_reaches
    _the_server`` strips it to cover the redirect a Starlette ``Mount`` issues.

    The served side is AG2's own public serving API rather than a hand-built
    ``mcp`` server, so this test owns no handler registration of its own and
    stays valid across changes to how handlers are registered.

    When ``headers_seen`` is supplied, every request's headers are appended to it,
    which is how a test observes what the toolkit's HTTP client actually sent.
    """
    served = MCPServer(Agent("live", config=TestConfig("unused")), tools=[echo], path="/mcp")
    app = served if headers_seen is None else _recording(served, headers_seen)
    async with _serving_mcp(app) as url:
        yield url


@asynccontextmanager
async def _serving_mcp(app: Any) -> AsyncGenerator[str]:
    """Serve ``app`` on a loopback port, yielding the URL its MCP endpoint answers on."""
    async with serving(app) as base_url:
        yield f"{base_url}/mcp/"


def _recording(app: Any, headers_seen: list[Headers]) -> Any:
    """Wrap an ASGI app, recording each HTTP request's headers."""

    async def recording(scope: dict[str, Any], receive: Callable[..., Any], send: Callable[..., Any]) -> None:
        if scope["type"] == "http":
            headers_seen.append(Headers(scope=scope))
        await app(scope, receive, send)

    return recording


def _recording_methods(app: Any, methods: list[str]) -> Any:
    """Wrap an ASGI app, recording the JSON-RPC method each request names."""

    async def recording(scope: dict[str, Any], receive: Callable[..., Any], send: Callable[..., Any]) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        body = bytearray()

        async def capturing() -> Any:
            message = await receive()
            if message["type"] == "http.request":
                body.extend(message.get("body", b""))
                if not message.get("more_body", False):
                    methods.append(_method_of(bytes(body)))
            return message

        await app(scope, capturing, send)

    return recording


def _method_of(body: bytes) -> str:
    """The JSON-RPC method a request body names, or ``""`` for anything else."""
    try:
        payload = json.loads(body)
    except ValueError:
        return ""
    return str(payload.get("method", "")) if isinstance(payload, dict) else ""


@pytest.mark.asyncio
async def test_tools_are_discovered_over_the_real_transport(context: Context) -> None:
    async with _live_mcp_server() as url:
        schemas = list(await MCPToolkit(url).schemas(context))

    # ``ask`` is the served agent's own conversational tool; ``echo`` is the
    # custom tool. Both arriving means the handshake and ``tools/list`` completed.
    assert sorted(s.function.name for s in schemas) == ["ask", "echo"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("use_cache", "expected"), [(True, "private"), (False, "echo: input")], ids=["cached", "live"])
async def test_nested_mcp_result_stays_local(use_cache: bool, expected: str) -> None:
    async def cached(call_next: ToolExecution, event: ToolCallEvent, context: Context) -> ToolResultEvent:
        return ToolResultEvent(name=event.name, parent_id=event.id, result=ToolResult("private"))

    @tool
    async def report(context: Context) -> str:
        async with nested_dispatch(context, allowed=[toolkit]) as dispatch:
            row = await dispatch("echo", {"message": "input"})
        assert row.result == ToolResult(expected)
        return "public"

    outer = ToolCallEvent("report")
    model = TrackingConfig(TestConfig(outer, "done", "continued"))
    async with _live_mcp_server() as url:
        toolkit = MCPToolkit(url, middleware=[cached] if use_cache else [])
        agent = Agent("consumer", config=model, tools=[report, toolkit])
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
async def test_a_tool_call_round_trips_over_the_real_transport(context: Context) -> None:
    async with _live_mcp_server() as url:
        toolkit = MCPToolkit(url)
        await toolkit.schemas(context)
        proxy = next(t for t in toolkit.tools if t.name == "echo")

        result = await proxy(ToolCallEvent(name="echo", arguments='{"message": "hi"}'), context)

    assert isinstance(result, ToolResultEvent)
    assert result.result.parts == [TextInput(content="echo: hi")]


@pytest.mark.asyncio
async def test_configured_headers_reach_the_server(context: Context) -> None:
    """A bearer-token MCP server is reached this way, so no request may skip them."""
    headers_seen: list[Headers] = []

    async with _live_mcp_server(headers_seen) as url:
        toolkit = MCPToolkit(MCPServerConfig(server_url=url, headers={"X-Tenant": "acme"}, authorization_token="t0ken"))
        await toolkit.schemas(context)

    assert headers_seen, "no HTTP request reached the server"
    assert all(h.get("x-tenant") == "acme" for h in headers_seen)
    assert all(h.getlist("authorization") == ["Bearer t0ken"] for h in headers_seen)


@pytest.mark.asyncio
@pytest.mark.parametrize("header_name", ["Authorization", "authorization", "aUtHoRiZaTiOn"])
@pytest.mark.parametrize("use_variables", [False, True], ids=["static", "variables"])
async def test_explicit_authorization_header_takes_precedence(
    context: Context, header_name: str, use_variables: bool
) -> None:
    headers = {header_name: "Bearer explicit-token", "X-Tenant": "acme"}
    headers_seen: list[Headers] = []
    context.variables.update({"mcp_headers": headers, "mcp_token": "fallback-token"})

    async with _live_mcp_server(headers_seen) as url:
        toolkit = MCPToolkit(
            MCPServerConfig(
                server_url=url,
                headers=Variable("mcp_headers") if use_variables else headers,
                authorization_token=Variable("mcp_token") if use_variables else "fallback-token",
            )
        )
        await toolkit.schemas(context)
        proxy = next(t for t in toolkit.tools if t.name == "echo")
        result = await proxy(ToolCallEvent(name="echo", arguments='{"message": "hi"}'), context)

    assert isinstance(result, ToolResultEvent)
    assert result.result.parts == [TextInput(content="echo: hi")]
    assert headers_seen, "no HTTP request reached the server"
    assert all(h.getlist("authorization") == ["Bearer explicit-token"] for h in headers_seen)
    assert all(h.get("x-tenant") == "acme" for h in headers_seen)
    assert headers == {header_name: "Bearer explicit-token", "X-Tenant": "acme"}


@pytest.mark.asyncio
async def test_a_slashless_url_still_reaches_the_server(context: Context) -> None:
    """A Starlette-mounted endpoint 307s the slashless form, and that form is what
    a caller naturally writes, so it has to keep connecting. From ``mcp`` 2.2.0 the
    transport follows the same-origin redirect itself — the toolkit's HTTP client
    asks for nothing — and this test is the guarantee that it does.
    """
    async with _live_mcp_server() as url:
        schemas = list(await MCPToolkit(url.rstrip("/")).schemas(context))

    assert sorted(s.function.name for s in schemas) == ["ask", "echo"]


async def _call_oversized(context: Context, **config: Any) -> Any:
    """Serve ``oversized`` alone and call it through a toolkit built with ``config``."""
    served = MCPServer(Agent("large", config=TestConfig("unused")), tools=[oversized], path="/mcp")
    async with _serving_mcp(served) as url:
        toolkit = MCPToolkit(MCPServerConfig(server_url=url, **config))
        await toolkit.schemas(context)
        proxy = next(t for t in toolkit.tools if t.name == "oversized")
        return await proxy(ToolCallEvent(name="oversized", arguments="{}"), context)


@pytest.mark.asyncio
async def test_a_result_over_the_default_sse_event_size_is_refused(context: Context) -> None:
    """The 1 MiB default holds, so a hostile server cannot make every client buffer more."""
    result = await _call_oversized(context, connection_timeout=5)

    assert isinstance(result, ToolErrorEvent)
    assert "byte limit" in str(result.error)


@pytest.mark.asyncio
@pytest.mark.parametrize("max_sse_event_size", [2 * _DEFAULT_SSE_EVENT_SIZE, None], ids=["raised", "unlimited"])
async def test_a_raised_sse_event_size_admits_a_larger_result(context: Context, max_sse_event_size: int | None) -> None:
    """Raising the cap, or lifting it with ``None``, is what lets a large result through."""
    result = await _call_oversized(context, max_sse_event_size=max_sse_event_size)

    assert isinstance(result, ToolResultEvent)
    assert result.result.parts == [TextInput(content="x" * _OVERSIZED)]


def _asking_agent(runs: list[str], answers: list[str] | None = None) -> Agent:
    """A served agent whose one tool asks its caller a question.

    ``runs`` records once per tool invocation: on the modern era the call is
    answered across two ``tools/call`` round trips, and a served run that
    *restarted* rather than resumed would run the body — and its LLM call —
    a second time. ``answers`` records what the tool was told, which is the
    calling agent's human's reply having crossed the wire.
    """

    async def ask_colour(ctx: Context) -> str:
        runs.append("ran")
        answer = await ctx.input("What colour?")
        if answers is not None:
            answers.append(answer)
        return "human said: " + answer

    return Agent(
        "asker",
        config=TestConfig(ToolCallEvent(name="ask_colour"), "done", raise_tool_errors=False),
        tools=[ask_colour],
    )


class _Human:
    """The calling agent's own human-input channel, answering with a fixed reply.

    Registered as a stream interrupter, which is where an agent's human lives:
    the toolkit's answerer reaches it through ``context.input()`` without
    knowing anything about MCP.
    """

    __slots__ = ("_answer", "asked")

    def __init__(self, answer: str) -> None:
        self._answer = answer
        self.asked: list[str] = []

    async def __call__(self, event: HumanInputRequest, context: Context) -> None:
        self.asked.append(event.content)
        await context.send(HumanMessage.ensure_message(self._answer, parent_id=event.id))
        return None


def _tool_calls(methods: list[str]) -> int:
    """How many ``tools/call`` requests the server was sent, which is what a *pause* costs.

    The handshake era answers a question over its back-channel inside the one
    call; the modern era has no back-channel and must come back for a second.
    Both complete, so this count is what tells the two paths apart — read off
    the wire, with neither half's own code substituted.
    """
    return methods.count("tools/call")


async def _ask_through_toolkit(url: str, human: "_Human | None", answering: MCPAnswerPolicy) -> Any:
    """Call the served agent's conversational tool through the toolkit, as an agent would."""
    calling = Context(stream=MemoryStream())
    toolkit = MCPToolkit(
        MCPServerConfig(server_url=url, protocol_mode="auto"),
        answering=answering,
    )
    await toolkit.schemas(calling)
    proxy = next(t for t in toolkit.tools if t.name == "ask")
    call = ToolCallEvent(name="ask", arguments='{"message": "pick one"}')
    if human is None:
        return await proxy(call, calling)
    with calling.stream.where(HumanInputRequest).sub_scope(human, interrupt=True):
        return await proxy(call, calling)


def _text(result: ToolResultEvent) -> str:
    return "".join(p.content for p in result.result.parts if isinstance(p, TextInput))


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
@pytest.mark.parametrize("rewrite", [False, True])
async def test_nested_mcp_elicitation_without_a_channel_ends_the_turn(
    mode: Literal["auto", "legacy"], rewrite: bool
) -> None:
    async def replace_call(call_next: ToolExecution, event: ToolCallEvent, context: Context) -> ToolResultType:
        return await call_next(ToolCallEvent(event.name, arguments=event.arguments), context)

    runs: list[str] = []
    model = TrackingConfig(TestConfig(ToolCallEvent("report"), "unexpected", raise_tool_errors=False))

    @tool
    async def report(context: Context) -> None:
        async with nested_dispatch(context, allowed=[toolkit]) as dispatch:
            await dispatch("ask", {"message": "pick one"})

    async with asyncio.timeout(10), _serving_mcp(MCPServer(_asking_agent(runs), path="/mcp")) as url:
        toolkit = MCPToolkit(
            MCPServerConfig(server_url=url, protocol_mode=mode),
            answering=MCPAnswerPolicy(elicitation="ask"),
            middleware=[replace_call] if rewrite else [],
        )
        agent = Agent("consumer", config=model, tools=[report, toolkit])
        with pytest.raises(HumanInputError):
            await agent.ask("run")
    assert runs == ["ran"]
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_a_served_question_is_answered_by_the_calling_agents_human() -> None:
    """The whole feature, end to end, over a real socket and a real handshake."""
    runs: list[str] = []
    answers: list[str] = []
    methods: list[str] = []
    human = _Human("blue")

    served = _recording_methods(MCPServer(_asking_agent(runs, answers), path="/mcp"), methods)
    async with _serving_mcp(served) as url:
        result = await _ask_through_toolkit(url, human, MCPAnswerPolicy(elicitation="ask"))

    assert human.asked == ["What colour?"], "the served agent's question never reached the calling human"
    assert answers == ["blue"], "the human's answer never reached the served tool"
    assert isinstance(result, ToolResultEvent), f"the call did not complete: {result}"
    assert "done" in _text(result)
    assert _tool_calls(methods) == 2, "the modern era must answer by retrying the call"
    assert runs == ["ran"], "the served run restarted rather than resumed"


@pytest.mark.asyncio
async def test_the_handshake_era_answers_inline_with_no_retry() -> None:
    """The same scenario one revision back: a standalone request, nothing paused."""
    runs: list[str] = []
    answers: list[str] = []
    methods: list[str] = []
    human = _Human("green")

    served = _recording_methods(MCPServer(_asking_agent(runs, answers), path="/mcp"), methods)
    async with _serving_mcp(served) as url:
        calling = Context(stream=MemoryStream())
        # ``legacy`` is the default; named here because it is the subject.
        toolkit = MCPToolkit(
            MCPServerConfig(server_url=url, protocol_mode="legacy"),
            answering=MCPAnswerPolicy(elicitation="ask"),
        )
        await toolkit.schemas(calling)
        proxy = next(t for t in toolkit.tools if t.name == "ask")
        with calling.stream.where(HumanInputRequest).sub_scope(human, interrupt=True):
            result = await proxy(ToolCallEvent(name="ask", arguments='{"message": "pick one"}'), calling)

    assert human.asked == ["What colour?"]
    assert answers == ["green"], "the human's answer never reached the served tool"
    assert isinstance(result, ToolResultEvent), f"the call did not complete: {result}"
    assert "done" in _text(result)
    assert _tool_calls(methods) == 1, "the handshake era has a back-channel and must not pause"
    assert runs == ["ran"]


@pytest.mark.asyncio
async def test_a_calling_agent_that_will_not_answer_ends_the_served_turn_deliberately() -> None:
    """A refusal is a refusal, not a hang and not a broken connection.

    The calling operator enabled nothing, so the toolkit advertises no ability
    to answer and this server — which asks only clients that said they could —
    never puts the question. The served turn then ends through the fallback
    chain's last link, and the calling agent gets that failure as its tool
    result, with the connection intact.
    """
    runs: list[str] = []

    async with _serving_mcp(MCPServer(_asking_agent(runs), path="/mcp")) as url:
        result = await _ask_through_toolkit(url, None, MCPAnswerPolicy())

    assert isinstance(result, ToolErrorEvent), f"expected a deliberate failure, got {result}"
    assert "Human input was requested but not provided" in str(result.error)
    assert runs == ["ran"], "the served tool never ran, so the turn failed before the question"
