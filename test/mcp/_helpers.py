# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Shared scaffolding for the MCP suite: everything incidental to what a test asserts."""

import asyncio
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from typing import Protocol, TypedDict
from unittest.mock import Mock

import httpx
from mcp import ClientSession
from mcp.client.session import ClientRequestContext
from mcp.server.context import ServerRequestContext
from mcp.server.session import ServerSession
from mcp.server.streamable_http import CONTENT_TYPE_JSON, CONTENT_TYPE_SSE, MCP_SESSION_ID_HEADER
from mcp.shared.inbound import MCP_PROTOCOL_VERSION_HEADER
from mcp.types import (
    CallToolResult,
    ClientCapabilities,
    DiscoverResult,
    ElicitRequestParams,
    ElicitResult,
    ElicitationCapability,
    InputRequest,
    InputRequiredResult,
    InputResponse,
    InputResponses,
    ListToolsResult,
    ServerCapabilities,
    TextContent,
)
from mcp.types import Tool as MCPTool
from mcp_types.version import LATEST_HANDSHAKE_VERSION, LATEST_MODERN_VERSION
from pydantic import BaseModel
from starlette.requests import Request

from ag2 import Agent, Context
from ag2.agent import TResult
from ag2.events import BaseEvent, ModelRequest, TextInput, ToolCallEvent
from ag2.hitl import HumanHook
from ag2.mcp import MCPServer
from ag2.mcp.elicitation import ANSWER_FIELD, input_request
from ag2.mcp.pause import SuspendedTurn
from ag2.mcp.sessions import CONVERSATION_META_KEY
from ag2.mcp.testing import tool_result_text
from ag2.testing import Gate, TestConfig, TrackingConfig

ElicitationCallback = Callable[[ClientRequestContext, ElicitRequestParams], Awaitable[ElicitResult]]


class Connector(Protocol):
    def __call__(
        self, server: MCPServer[TResult], /, *, raise_exceptions: bool = True
    ) -> AbstractAsyncContextManager[ClientSession]: ...


class Weather(BaseModel):
    """A response schema, for the tests that need the served agent to have one."""

    city: str
    temp_c: float


text_of = first_text = tool_result_text


async def server_capabilities(session: ClientSession) -> ServerCapabilities:
    # Modern clients synthesize cached capabilities; only discover asks the server.
    if session.protocol_version == LATEST_MODERN_VERSION:
        discovered = await session.send_discover(LATEST_MODERN_VERSION)
        return DiscoverResult.model_validate(discovered).capabilities
    capabilities = session.server_capabilities
    assert capabilities is not None
    return capabilities


def tool_named(result: ListToolsResult, name: str) -> MCPTool:
    """The advertised tool called ``name``."""
    return next(tool for tool in result.tools if tool.name == name)


def greeter(reply: str = "hi", *, name: str = "greeter") -> Agent:
    """An agent that answers ``reply`` and does nothing else."""
    return Agent(name, config=TestConfig(reply))


make_agent = greeter


@dataclass
class Asked:
    """What an :func:`asking_agent`'s tool did.

    ``answers`` is what ``context.input()`` returned, ``outcomes`` how each ask
    ended — ``"answered"``, or the name of the exception that ended it — and
    ``runs`` how many times the tool body was entered: a restart enters it twice.
    """

    answers: list[str] = field(default_factory=list)
    outcomes: list[str] = field(default_factory=list)
    runs: int = 0
    finished: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(0))

    async def wait_until_finished(self, count: int = 1) -> None:
        async with asyncio.timeout(5):
            for _ in range(count):
                await self.finished.acquire()


def asking_agent(
    asked: "Asked | None" = None,
    *,
    questions: Sequence[str] = ("What colour?",),
    timeout: float | None = None,
    before_input: Gate | None = None,
    after_input: Gate | None = None,
    hitl_hook: HumanHook | None = None,
) -> Agent:
    """An agent whose one tool asks the human ``questions``, in order.

    What the tool did is recorded into ``asked``, which is the assertion that
    matters: the turn completing proves only that *something* answered.
    """

    async def ask_human(ctx: Context) -> str:
        if asked is not None:
            asked.runs += 1
        collected: list[str] = []
        try:
            if before_input is not None:
                await before_input.pause()
            for question in questions:
                answer = await ctx.input(question, timeout=timeout)
                collected.append(answer)
                if asked is not None:
                    asked.answers.append(answer)
                    asked.outcomes.append("answered")
            if after_input is not None:
                await after_input.pause()
        except BaseException as exc:
            if asked is not None:
                asked.outcomes.append(type(exc).__name__)
            raise
        finally:
            if asked is not None:
                asked.finished.release()
        return "human said: " + ", ".join(collected)

    return Agent(
        "asker",
        config=TestConfig(ToolCallEvent(name="ask_human"), "done", raise_tool_errors=False),
        tools=[ask_human],
        hitl_hook=hitl_hook,
    )


def accepting(answer: str) -> ElicitResult:
    """The wire answer a client sends when its human replies ``answer``."""
    return ElicitResult(action="accept", content={ANSWER_FIELD: answer})


def answering(answer: str, *, seen: list[str] | None = None) -> ElicitationCallback:
    """A client that replies ``answer``, recording into ``seen`` what it was asked."""

    async def callback(context: ClientRequestContext, params: ElicitRequestParams) -> ElicitResult:
        if seen is not None:
            seen.append(params.message)
        return accepting(answer)

    return callback


def refusing(action: str = "decline", *, seen: list[str] | None = None) -> ElicitationCallback:
    """A client whose human refuses — declining the question, or dismissing it."""

    async def callback(context: ClientRequestContext, params: ElicitRequestParams) -> ElicitResult:
        if seen is not None:
            seen.append(params.message)
        return ElicitResult(action=action)

    return callback


async def declares_elicitation(context: ClientRequestContext, params: ElicitRequestParams) -> ElicitResult:
    """A callback supplied only so the client declares that it can answer.

    Never invoked: the modern era carries the question back as the call's result.
    """
    raise AssertionError("a modern-era question is answered by retrying, not through the callback")


async def ask(
    session: ClientSession,
    message: str = "go",
    *,
    conversation: str | None = None,
    input_responses: InputResponses | None = None,
    request_state: str | None = None,
) -> CallToolResult | InputRequiredResult:
    """Call the conversational tool once, ready for the modern era's paused result.

    ``allow_input_required=True`` keeps a pause a *result* rather than a raised
    error, and a handshake-era server never returns one, so both eras come here.
    """
    arguments = {"message": message}
    if conversation is not None:
        arguments["conversation"] = conversation
    return await session.call_tool(
        "ask", arguments, allow_input_required=True, input_responses=input_responses, request_state=request_state
    )


def outstanding(paused: InputRequiredResult) -> tuple[str, InputRequest]:
    """The one request a paused round came back with, and the key naming it."""
    ((key, request),) = (paused.input_requests or {}).items()
    return key, request


class RetryArguments(TypedDict):
    input_responses: InputResponses
    request_state: str | None


def retry_arguments(paused: InputRequiredResult, response: InputResponse) -> RetryArguments:
    """Pair the reply with the request key and state from the same round."""
    key, _ = outstanding(paused)
    return {"input_responses": {key: response}, "request_state": paused.request_state}


async def answer(
    session: ClientSession,
    paused: InputRequiredResult,
    response: InputResponse,
    *,
    message: str = "go",
    conversation: str | None = None,
) -> CallToolResult | InputRequiredResult:
    """Retry ``paused``'s call, answering the question it came back with.

    The boundary binds state to its call's arguments, so the retry repeats the
    ``message`` and ``conversation`` the paused call was made with.
    """
    return await ask(session, message, conversation=conversation, **retry_arguments(paused, response))


def handle_of(result: CallToolResult) -> str:
    """The conversation handle a result carries, as a programmatic client reads it."""
    assert result.meta is not None
    handle = result.meta[CONVERSATION_META_KEY]
    assert isinstance(handle, str)
    return handle


async def asks_twice(turn: SuspendedTurn) -> CallToolResult:
    """Stand in for a held turn with a second question behind the first."""
    await turn.ask(input_request("First?"))
    await turn.ask(input_request("Second?"))
    return _finished()


async def held_turn(gate: Gate) -> CallToolResult:
    """Keep a turn in flight until the test releases it or the server reclaims it."""
    await gate.pause()
    return _finished()


def _finished() -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text="done")])


class Clock:
    """A monotonic clock a test advances by hand."""

    __slots__ = ("_now",)

    def __init__(self, now: float = 1000.0) -> None:
        self._now = now

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


JSON_HEADERS = {"Accept": f"{CONTENT_TYPE_JSON}, {CONTENT_TYPE_SSE}", "Content-Type": CONTENT_TYPE_JSON}
"""What a client sends on a POST to the streamable-HTTP endpoint."""


def initialize_request(*, request_id: int = 1, version: str = LATEST_HANDSHAKE_VERSION) -> dict[str, object]:
    """The ``initialize`` handshake a handshake-era client opens a session with."""
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "initialize",
        "params": {
            "protocolVersion": version,
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    }


async def open_handshake_session(
    client: httpx.AsyncClient, *, request_id: int = 1, version: str = LATEST_HANDSHAKE_VERSION, token: str | None = None
) -> dict[str, str]:
    """Initialize an HTTP session and return the headers needed to continue it."""
    headers = {**JSON_HEADERS, MCP_PROTOCOL_VERSION_HEADER: version}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    response = await client.post(
        "/mcp", headers=headers, json=initialize_request(request_id=request_id, version=version)
    )
    assert response.status_code == 200, response.text
    headers[MCP_SESSION_ID_HEADER] = response.headers[MCP_SESSION_ID_HEADER]
    await client.post("/mcp", headers=headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    return headers


def request_context(
    request: Request | None = None, *, protocol_version: str = LATEST_HANDSHAKE_VERSION
) -> ServerRequestContext[None, Request]:
    """An executor call with no back-channel to the client."""
    return ServerRequestContext(
        session=Mock(
            spec_set=ServerSession,
            client_capabilities=ClientCapabilities(elicitation=ElicitationCapability()),
            can_send_request=False,
        ),
        lifespan_context=None,
        protocol_version=protocol_version,
        method="tools/call",
        request_id=1,
        request=request,
    )


def user_texts(events: Iterable[BaseEvent]) -> list[str]:
    """The user-side text of each turn recorded in ``events``."""
    return [
        part.content for e in events if isinstance(e, ModelRequest) for part in e.parts if isinstance(part, TextInput)
    ]


class RecordingConfig(TrackingConfig):
    @property
    def prompts(self) -> list[list[str]]:
        """The text inputs replayed on each turn: one list per turn, in order."""
        return [list(call.input_texts) for call in self.calls]
