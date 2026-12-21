# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""A deterministic served tool asking the calling client for something.

A plain ``@mcp_tool`` function served next to the conversational tool can ask
too, through the SDK's resolver mechanism. The contract is the opposite of the
conversational tool's, which is why the two live apart: a resolver runs again on
every round, while a held turn resumes where it stopped and re-runs nothing.
"""

import asyncio
from inspect import isawaitable
from typing import Annotated, Any

import pytest
from dirty_equals import IsPartialDict
from mcp import ClientSession
from mcp.client.extension import advertise
from mcp.client.session import ClientRequestContext
from mcp.server.apps import APP_MIME_TYPE, EXTENSION_ID
from mcp.server.mcpserver import Elicit, ListRoots, Resolve
from mcp.types import (
    CallToolResult,
    ElicitRequest,
    ElicitRequestParams,
    ElicitResult,
    InputRequiredResult,
    InputResponses,
    ListRootsRequest,
    ListRootsResult,
    Root,
    TextContent,
)
from pydantic import BaseModel

from ag2 import Depends
from ag2.mcp import MCPApp, MCPFunctionTool, MCPServer, mcp_tool
from ag2.mcp.testing import connect, connect_modern
from ag2.testing import Gate

from ._helpers import greeter, outstanding


class Colour(BaseModel):
    answer: str


# Module level, so the resolver's wire key is stable across rounds the way the
# SDK derives it (``module:qualname``); a closure per test would not be.
RESOLVER_RUNS: list[str] = []
BODY_RUNS: list[str] = []


def pick_colour() -> Elicit[Colour]:
    """Ask the client's human, once per round this resolver is still unanswered."""
    RESOLVER_RUNS.append("resolver")
    return Elicit("What colour?", Colour)


@mcp_tool
def paint(room: str, colour: Annotated[Colour, Resolve(pick_colour)]) -> str:
    """Paint a room the colour the client's human picked."""
    BODY_RUNS.append("body")
    return f"painted {room} {colour.answer}"


def project_roots() -> ListRoots:
    """Read the client's roots — available here, and *not* to a conversational turn.

    The served agent has no filesystem of its own to scope, so the spec excluded
    roots there; a deterministic tool may well be the code that wants them.
    """
    return ListRoots()


@mcp_tool
def where(roots: Annotated[ListRootsResult, Resolve(project_roots)]) -> str:
    """Report the directories the calling client says its work lives in."""
    return ", ".join(str(root.uri) for root in roots.roots)


@pytest.fixture(autouse=True)
def _reset() -> None:
    RESOLVER_RUNS.clear()
    BODY_RUNS.clear()


def served() -> MCPServer:
    return MCPServer(greeter("unused", name="host"), tools=[paint])


def rooted() -> MCPServer:
    return MCPServer(greeter("unused", name="host"), tools=[where])


async def lists_one_root(context: ClientRequestContext) -> ListRootsResult:
    return ListRootsResult(roots=[Root(uri="file:///work")])


def accepts(colour: str) -> ElicitResult:
    """A ``Colour`` the client's human picked, as the wire carries it."""
    return ElicitResult(action="accept", content={"answer": colour})


async def accepts_blue(context: ClientRequestContext, params: ElicitRequestParams) -> ElicitResult:
    return accepts("blue")


async def _call(
    session: ClientSession, *, input_responses: InputResponses | None = None, request_state: str | None = None
) -> CallToolResult | InputRequiredResult:
    return await session.call_tool(
        "paint",
        {"room": "kitchen"},
        allow_input_required=True,
        input_responses=input_responses,
        request_state=request_state,
    )


async def _answer(
    session: ClientSession, paused: InputRequiredResult, response: ElicitResult
) -> CallToolResult | InputRequiredResult:
    """Retry the paused call, answering the question it came back with."""
    key, _request = outstanding(paused)
    return await _call(session, input_responses={key: response}, request_state=paused.request_state)


@pytest.mark.asyncio
class TestTheModernEraRoundTrip:
    async def test_the_question_comes_back_as_the_calls_result(self) -> None:
        async with connect_modern(served(), elicitation_callback=accepts_blue) as session:
            first = await _call(session)

        assert isinstance(first, InputRequiredResult)
        _key, request = outstanding(first)
        assert isinstance(request, ElicitRequest)
        assert request.params.message == "What colour?"
        assert BODY_RUNS == [], "the body ran before its parameter was resolved"

    async def test_the_answered_retry_completes_the_call(self) -> None:
        async with connect_modern(served(), elicitation_callback=accepts_blue) as session:
            first = await _call(session)
            assert isinstance(first, InputRequiredResult)
            final = await _answer(session, first, accepts("blue"))

        assert not isinstance(final, InputRequiredResult)
        assert final.is_error is False
        assert final.content == [TextContent(type="text", text="painted kitchen blue")]

    async def test_the_resolver_re_runs_every_round_and_the_body_runs_once(self) -> None:
        """The documented contract, pinned: this is why a resolver must be idempotent."""
        async with connect_modern(served(), elicitation_callback=accepts_blue) as session:
            first = await _call(session)
            assert isinstance(first, InputRequiredResult)
            await _answer(session, first, accepts("blue"))

        assert RESOLVER_RUNS == ["resolver", "resolver"], "the resolver body did not re-run on the answered round"
        assert BODY_RUNS == ["body"], "the tool body ran on a round that had nothing to run with"

    async def test_a_resolver_can_ask_for_the_clients_roots(self) -> None:
        """Elicitation is not the only marker the pass-through carries."""
        async with connect_modern(rooted(), list_roots_callback=lists_one_root) as session:
            first = await session.call_tool("where", {}, allow_input_required=True)
            assert isinstance(first, InputRequiredResult)
            key, request = outstanding(first)
            assert isinstance(request, ListRootsRequest)
            final = await session.call_tool(
                "where",
                {},
                allow_input_required=True,
                input_responses={key: ListRootsResult(roots=[Root(uri="file:///work")])},
                request_state=first.request_state,
            )

        assert not isinstance(final, InputRequiredResult)
        assert final.is_error is False
        assert final.content == [TextContent(type="text", text="file:///work")]

    async def test_the_resolved_parameter_is_not_advertised(self) -> None:
        """The caller supplies ``room``; ``colour`` is what the tool goes and asks for."""
        async with connect_modern(served(), elicitation_callback=accepts_blue) as session:
            tools = {t.name: t for t in (await session.list_tools()).tools}

        schema = tools["paint"].input_schema
        assert set(schema["properties"]) == {"room"}


@pytest.mark.asyncio
async def test_the_handshake_era_answers_the_question_inline_with_no_second_round() -> None:
    """That era has a back-channel, so the answer arrives inside the one call."""
    async with connect(served(), elicitation_callback=accepts_blue) as session:
        result = await session.call_tool("paint", {"room": "kitchen"})

    assert result.is_error is False
    assert result.content == [TextContent(type="text", text="painted kitchen blue")]
    assert RESOLVER_RUNS == ["resolver"], "the inline path ran the resolver more than once"
    assert BODY_RUNS == ["body"]


@pytest.mark.asyncio
@pytest.mark.parametrize("modern", [False, True])
async def test_an_app_bound_tool_retains_its_resolver(modern: bool) -> None:
    """An app stamps the answer, not the request for input."""
    app = MCPApp("ui://paint/card", "<p>Paint</p>")
    app.tool(paint)
    server = MCPServer(greeter("unused", name="host"), apps=[app])

    extension = {"mimeTypes": [APP_MIME_TYPE]}
    connection = (
        connect_modern(server, elicitation_callback=accepts_blue, extensions=[advertise(EXTENSION_ID, extension)])
        if modern
        else connect(server, elicitation_callback=accepts_blue, extensions={EXTENSION_ID: extension})
    )
    async with connection as session:
        listed = {tool.name: tool for tool in (await session.list_tools()).tools}
        if modern:
            first = await _call(session)
            assert isinstance(first, InputRequiredResult)
            assert "ai.ag2/tool" not in (first.meta or {})
            result = await _answer(session, first, accepts("blue"))
        else:
            result = await session.call_tool("paint", {"room": "kitchen"})

    assert listed["paint"].meta == {"ui": {"resourceUri": "ui://paint/card"}}
    assert isinstance(result, CallToolResult)
    assert result.content == [TextContent(type="text", text="painted kitchen blue")]
    assert result.meta == IsPartialDict({"ai.ag2/tool": "paint"})


@pytest.mark.asyncio
async def test_resolver_wait_keeps_caller_bindings_and_di_separate() -> None:
    gate = Gate()

    async def choose_colour(room: str) -> str:
        await gate.pause()
        return f"blue for {room}"

    def finish() -> str:
        return "matte"

    @mcp_tool
    def decorate(
        room: str, colour: Annotated[str, Resolve(choose_colour)], texture: Annotated[str, Depends(finish)]
    ) -> str:
        return f"{room}: {colour}, {texture}"

    arguments = {"room": "kitchen"}
    async with asyncio.TaskGroup() as tasks:
        pending = tasks.create_task(decorate.call(arguments))
        await gate.wait_until_running(timeout=2)
        arguments["room"] = "hall"
        gate.release()

    result = pending.result()
    assert not isinstance(result, InputRequiredResult)
    assert result.content == [TextContent(type="text", text="kitchen: blue for kitchen, matte")]


@pytest.mark.asyncio
async def test_resolve_parameters_are_not_public_inputs() -> None:
    arguments = {"room": "kitchen", "colour": "blue"}
    with pytest.raises(ValueError, match="reserved parameter names: colour"):
        await paint.call(arguments)

    async with connect(served()) as session:
        result = await session.call_tool("paint", arguments)

    assert result.is_error is True
    assert RESOLVER_RUNS == []
    assert BODY_RUNS == []


@pytest.mark.asyncio
async def test_resolve_and_dependencies_must_have_distinct_bindings() -> None:
    def shade() -> str:
        return "blue"

    def format_label(colour: Annotated[str, Depends(shade)]) -> str:
        return colour.upper()

    @mcp_tool
    def caption(colour: Annotated[str, Resolve(shade)], label: Annotated[str, Depends(format_label)]) -> str:
        return f"{colour}: {label}"

    with pytest.raises(ValueError, match="conflict with dependency injection: colour"):
        await caption.call({})


@pytest.mark.asyncio
async def test_handlers_remain_callable_for_manual_and_decorated_tools() -> None:
    def caption(label: str) -> str:
        return label.upper()

    def handle(arguments: dict[str, Any], context: object) -> str:
        return caption(arguments["label"])

    manual = MCPFunctionTool("caption", "A caption", handle)
    decorated = mcp_tool(caption)
    arguments = {"label": "sample"}

    assert manual.handler(arguments, None) == "SAMPLE"
    outcome = decorated.handler(arguments, None)
    assert (await outcome if isawaitable(outcome) else outcome) == "SAMPLE"
    result = await manual.call(arguments)
    assert not isinstance(result, InputRequiredResult)
    assert result.content == [TextContent(type="text", text="SAMPLE")]

    app = MCPApp("ui://caption/card", "<p>Caption</p>")
    bound = app.tool(manual)
    outcome = bound.handler(arguments, None)
    assert (await outcome if isawaitable(outcome) else outcome) == CallToolResult(
        content=[TextContent(type="text", text="SAMPLE")], _meta={"ai.ag2/tool": "caption"}
    )
    assert manual.handler(arguments, None) == "SAMPLE"


@pytest.mark.asyncio
async def test_handler_accepts_an_already_resolved_value() -> None:
    def shade() -> str:
        pytest.fail("Calling handler directly must not run a resolver")

    @mcp_tool
    def caption(colour: Annotated[str, Resolve(shade)]) -> str:
        return colour.upper()

    arguments = {"colour": "blue"}
    outcome = caption.handler(arguments, None)
    assert (await outcome if isawaitable(outcome) else outcome) == "BLUE"

    app = MCPApp("ui://caption/card", "<p>Caption</p>")
    bound = app.tool(caption)
    outcome = bound.handler(arguments, None)
    assert (await outcome if isawaitable(outcome) else outcome) == CallToolResult(
        content=[TextContent(type="text", text="BLUE")], _meta={"ai.ag2/tool": "caption"}
    )
