# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""A served agent whose reasoning runs on the *calling client's* model.

These tests pin that it is a decision: off unless asked for, never quietly
substituted, and never quietly absent. Both eras are covered — a standalone
``sampling/createMessage`` up to 2025-11-25, and from 2026-07-28 a request
returned as the call's result and answered by the client's retry.
"""

import pytest
from mcp import MCPDeprecationWarning
from mcp.client.session import ClientRequestContext
from mcp.shared.exceptions import MCPError
from mcp.types import (
    MISSING_REQUIRED_CLIENT_CAPABILITY,
    CreateMessageRequest,
    CreateMessageRequestParams,
    CreateMessageResult,
    ErrorData,
    ImageContent,
    InputRequiredResult,
    SamplingMessage,
    TextContent,
)

from ag2 import Agent
from ag2.events import ModelMessage, ModelRequest, ModelResponse, MultipartModelMessage, TextInput
from ag2.mcp import MCPServer
from ag2.mcp.sampling import to_sampling_messages
from ag2.mcp.testing import connect, connect_modern
from ag2.testing import TestConfig

from ._helpers import answer, ask, first_text, greeter, handle_of, outstanding

ASKED: list[CreateMessageRequestParams] = []


@pytest.fixture(autouse=True)
def _reset() -> None:
    ASKED.clear()


async def lends_its_model(context: ClientRequestContext, params: CreateMessageRequestParams) -> CreateMessageResult:
    """A client that answers completions — and records what it was asked for."""
    ASKED.append(params)
    return CreateMessageResult(
        role="assistant",
        content=TextContent(type="text", text="the caller's model says hello"),
        model="caller-model-v1",
        stopReason="end_turn",
    )


def borrowing(*, config: TestConfig | None = None) -> MCPServer:
    """A server whose agent has no model of its own unless one is passed."""
    return MCPServer(Agent("borrower", config=config), client_model=True)


def completed(text: str) -> CreateMessageResult:
    """What a client sends back when its model answered with ``text``."""
    return CreateMessageResult(
        role="assistant",
        content=TextContent(type="text", text=text),
        model="caller-model-v1",
    )


async def answering_one(context: ClientRequestContext, params: CreateMessageRequestParams) -> CreateMessageResult:
    """A client that answers every completion the same way, recording each ask."""
    ASKED.append(params)
    return completed("caller-model-answer-one")


@pytest.mark.asyncio
async def test_true_is_the_whole_of_the_common_case() -> None:
    """Asking for the feature at all is one boolean; there is no class to name."""
    server = MCPServer(Agent("borrower"), client_model=True)

    async with connect(server, sampling_callback=lends_its_model) as session:
        result = await session.call_tool("ask", {"message": "hi"})

    assert result.is_error is False
    assert first_text(result) == "the caller's model says hello"


@pytest.mark.asyncio
async def test_the_handshake_era_runs_the_agents_turn_on_the_callers_model() -> None:
    async with connect(borrowing(), sampling_callback=lends_its_model) as session:
        result = await session.call_tool("ask", {"message": "think about it"})

    assert result.is_error is False
    assert first_text(result) == "the caller's model says hello"
    [asked] = ASKED
    assert [block.text for block in _texts(asked)] == ["think about it"]


@pytest.mark.asyncio
async def test_a_second_turn_sees_the_first_turns_peer_answer() -> None:
    """A borrowed model is not stateless across turns: the second sampling
    request carries the first turn's peer answer as an assistant message."""
    server = MCPServer(Agent("borrower"), client_model=True, sessions=True)

    async with connect(server, sampling_callback=answering_one) as session:
        first = await session.call_tool("ask", {"message": "first question"})
        assert first.is_error is False
        second = await session.call_tool("ask", {"message": "second question", "conversation": handle_of(first)})

    assert second.is_error is False
    assert first_text(second) == "caller-model-answer-one"
    assert len(ASKED) == 2
    assert _role_texts(ASKED[0]) == [("user", "first question")]
    assert _role_texts(ASKED[1]) == [
        ("user", "first question"),
        ("assistant", "caller-model-answer-one"),
        ("user", "second question"),
    ]


@pytest.mark.asyncio
class TestTheModernEra:
    async def test_the_completion_request_comes_back_as_the_calls_result(self) -> None:
        """No back-channel on this revision, so the request rides the same pause."""
        async with connect_modern(borrowing(), sampling_callback=lends_its_model) as session:
            first = await ask(session)

        assert isinstance(first, InputRequiredResult)
        _key, request = outstanding(first)
        assert isinstance(request, CreateMessageRequest)

    async def test_the_answered_retry_completes_the_turn(self) -> None:
        async with connect_modern(borrowing(), sampling_callback=lends_its_model) as session:
            first = await ask(session)
            assert isinstance(first, InputRequiredResult)
            final = await answer(session, first, completed("the caller's model says hello"))

        assert not isinstance(final, InputRequiredResult)
        assert final.is_error is False
        assert first_text(final) == "the caller's model says hello"


@pytest.mark.asyncio
class TestACompletionThisAgentCannotUse:
    """A borrowed model that answers with something unusable must fail loudly."""

    async def test_a_completion_with_no_text_block_is_refused_rather_than_read_as_silence(self) -> None:
        picture = CreateMessageResult(
            role="assistant",
            content=ImageContent(type="image", data="aGk=", mimeType="image/png"),
            model="caller-model-v1",
        )

        async with connect_modern(borrowing(), raise_exceptions=False, sampling_callback=lends_its_model) as session:
            first = await ask(session)
            assert isinstance(first, InputRequiredResult)
            final = await answer(session, first, picture)

        assert not isinstance(final, InputRequiredResult)
        assert final.is_error is True
        assert "carried no text" in first_text(final)
        assert "image" in first_text(final), "the failure does not say what the peer sent instead"

    async def test_an_empty_text_block_is_an_answer_and_is_kept(self) -> None:
        """A model is allowed to say nothing; that is not the same as sending no text."""
        async with connect_modern(borrowing(), raise_exceptions=False, sampling_callback=lends_its_model) as session:
            first = await ask(session)
            assert isinstance(first, InputRequiredResult)
            final = await answer(session, first, completed(""))

        assert not isinstance(final, InputRequiredResult)
        assert final.is_error is False


@pytest.mark.asyncio
class TestItIsADecision:
    async def test_a_server_that_did_not_enable_it_never_asks(self) -> None:
        """The default: the agent's own model answers, and the client is not touched."""
        server = MCPServer(greeter("my own answer", name="own-model"))

        async with connect(server, sampling_callback=lends_its_model) as session:
            result = await session.call_tool("ask", {"message": "hi"})

        assert result.is_error is False
        assert ASKED == [], "a server that never enabled sampling asked for a completion"

    async def test_a_client_that_cannot_sample_is_not_asked_and_the_turn_fails(self) -> None:
        """No capability declared, and no model of the agent's own: say so, do not improvise."""
        async with connect(borrowing(), raise_exceptions=False) as session:
            with pytest.raises(MCPError) as caught:
                await session.call_tool("ask", {"message": "hi"})

        assert caught.value.error == ErrorData(
            code=MISSING_REQUIRED_CLIENT_CAPABILITY,
            message=(
                "This server runs the agent on the calling client's model, and this client advertised no "
                "sampling capability. Connect with sampling enabled, or ask the operator to configure a model "
                "for the agent to fall back to."
            ),
            data={"requiredCapabilities": {"sampling": {}}},
        )
        assert ASKED == []

    async def test_an_agent_with_a_model_of_its_own_falls_back_to_it(self) -> None:
        """Having one *is* the fallback: a deployment holding a model would rather serve than fail."""
        server = borrowing(config=TestConfig("my own answer"))

        async with connect(server, raise_exceptions=False) as session:
            result = await session.call_tool("ask", {"message": "hi"})

        assert result.is_error is False
        assert first_text(result) == "my own answer"

    async def test_a_turn_needing_tools_refuses_rather_than_losing_them(self) -> None:
        """An agent whose tools silently vanished would answer as though it had none."""

        def look_up(query: str) -> str:
            """Look something up."""
            return "found"

        server = MCPServer(Agent("borrower", tools=[look_up]), client_model=True)

        async with connect(server, raise_exceptions=False, sampling_callback=lends_its_model) as session:
            result = await session.call_tool("ask", {"message": "hi"})

        assert result.is_error is True
        assert "cannot borrow the calling client's model" in first_text(result)
        assert ASKED == []


@pytest.mark.asyncio
async def test_the_sdk_s_deprecation_warning_reaches_the_operator() -> None:
    """MCP deprecated sampling in 2026-07-28 (SEP-2577), and AG2 does not suppress the SDK's warning."""
    with pytest.warns(MCPDeprecationWarning, match="sampling capability is deprecated"):
        async with connect(borrowing(), sampling_callback=lends_its_model) as session:
            result = await session.call_tool("ask", {"message": "think about it"})

    assert result.is_error is False


def test_to_sampling_messages_renders_model_responses_as_assistant_turns() -> None:
    """The history the agent loop replays carries ``ModelResponse``, not the
    transient ``ModelMessage`` inside it — so a response's text must render,
    whether it holds one message or a multipart one."""
    rendered = to_sampling_messages([
        ModelRequest([TextInput("What is 2+2?")]),
        ModelResponse(ModelMessage("4")),
        ModelRequest([TextInput("And 3+3?")]),
        ModelResponse(MultipartModelMessage(["6", "!"])),
    ])

    assert _role_texts_from(rendered) == [
        ("user", "What is 2+2?"),
        ("assistant", "4"),
        ("user", "And 3+3?"),
        ("assistant", "6!"),
    ]


def _texts(params: CreateMessageRequestParams) -> list[TextContent]:
    blocks: list[TextContent] = []
    for message in params.messages:
        content = message.content if isinstance(message.content, list) else [message.content]
        blocks.extend(block for block in content if isinstance(block, TextContent))
    return blocks


def _role_texts(params: CreateMessageRequestParams) -> list[tuple[str, str]]:
    """Each sampling message as a ``(role, joined text)`` pair, in order."""
    return _role_texts_from(params.messages)


def _role_texts_from(messages: list[SamplingMessage]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for message in messages:
        blocks = message.content if isinstance(message.content, list) else [message.content]
        pairs.append((message.role, "".join(block.text for block in blocks if isinstance(block, TextContent))))
    return pairs
