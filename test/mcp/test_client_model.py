# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""A served agent whose reasoning runs on the *calling client's* model.

These tests pin that it is a decision: off unless asked for, never quietly
substituted, and never quietly absent. Both eras are covered — a standalone
``sampling/createMessage`` up to 2025-11-25, and from 2026-07-28 a request
returned as the call's result and answered by the client's retry.
"""

from functools import partial
from typing import Literal

import pytest
from mcp import MCPDeprecationWarning
from mcp.client.session import ClientRequestContext, SamplingFnT
from mcp.shared.exceptions import MCPError
from mcp.types import (
    MISSING_REQUIRED_CLIENT_CAPABILITY,
    CallToolResult,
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
from ag2.events import ModelResponse, MultipartModelMessage
from ag2.mcp import MCPServer
from ag2.mcp.testing import connect, connect_modern
from ag2.testing import TestConfig

from ._helpers import answer, ask, first_text, greeter, handle_of, outstanding


async def record_sampling(
    context: ClientRequestContext,
    params: CreateMessageRequestParams,
    *,
    requests: list[CreateMessageRequestParams],
) -> CreateMessageResult:
    requests.append(params)
    return completed("the caller's model says hello")


@pytest.fixture
def sampling_requests() -> list[CreateMessageRequestParams]:
    return []


@pytest.fixture
def sampling_callback(sampling_requests: list[CreateMessageRequestParams]) -> SamplingFnT:
    return partial(record_sampling, requests=sampling_requests)


async def declares_sampling(context: ClientRequestContext, params: CreateMessageRequestParams) -> CreateMessageResult:
    """Advertise sampling in the modern era, where the answer comes via retry."""
    raise AssertionError("modern-era sampling should not invoke the callback")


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


@pytest.mark.asyncio
async def test_true_is_the_whole_of_the_common_case(sampling_callback: SamplingFnT) -> None:
    """Asking for the feature at all is one boolean; there is no class to name."""
    server = MCPServer(Agent("borrower"), client_model=True)

    async with connect(server, sampling_callback=sampling_callback) as session:
        result = await ask(session, "hi")

    assert isinstance(result, CallToolResult)
    assert result.is_error is False
    assert first_text(result) == "the caller's model says hello"


@pytest.mark.asyncio
class TestTheHandshakeEra:
    async def test_the_callers_model_receives_the_question(
        self, sampling_callback: SamplingFnT, sampling_requests: list[CreateMessageRequestParams]
    ) -> None:
        async with connect(borrowing(), sampling_callback=sampling_callback) as session:
            result = await ask(session, "think about it")

        assert isinstance(result, CallToolResult)
        assert result.is_error is False
        assert first_text(result) == "the caller's model says hello"
        [request] = sampling_requests
        assert request.messages == [text_message("user", "think about it")]

    async def test_the_callers_model_receives_its_previous_answer(
        self, sampling_callback: SamplingFnT, sampling_requests: list[CreateMessageRequestParams]
    ) -> None:
        server = MCPServer(Agent("borrower"), client_model=True, sessions=True)

        async with connect(server, sampling_callback=sampling_callback) as session:
            first = await ask(session, "first question")
            assert isinstance(first, CallToolResult)
            assert first.is_error is False
            second = await ask(session, "second question", conversation=handle_of(first))

        assert isinstance(second, CallToolResult)
        assert second.is_error is False
        first_request, second_request = sampling_requests
        assert first_request.messages == [text_message("user", "first question")]
        assert second_request.messages == [
            text_message("user", "first question"),
            text_message("assistant", "the caller's model says hello"),
            text_message("user", "second question"),
        ]

    async def test_the_callers_model_receives_a_multipart_answer_as_one_block(
        self, sampling_callback: SamplingFnT, sampling_requests: list[CreateMessageRequestParams]
    ) -> None:
        agent = Agent("borrower", config=TestConfig(ModelResponse(MultipartModelMessage(["First. ", "Second."]))))
        server = MCPServer(agent, client_model=True, sessions=True)

        # The first client has no sampling capability, so the agent's own model answers.
        async with connect(server) as session:
            first = await ask(session, "first question")
            assert isinstance(first, CallToolResult)
            assert first.is_error is False

        async with connect(server, sampling_callback=sampling_callback) as session:
            second = await ask(session, "second question", conversation=handle_of(first))

        assert isinstance(second, CallToolResult)
        assert second.is_error is False
        [request] = sampling_requests
        assert request.messages == [
            text_message("user", "first question"),
            text_message("assistant", "First. Second."),
            text_message("user", "second question"),
        ]


@pytest.mark.asyncio
class TestTheModernEra:
    async def test_the_completion_request_comes_back_as_the_calls_result(self) -> None:
        """No back-channel on this revision, so the request rides the same pause."""
        async with connect_modern(borrowing(), sampling_callback=declares_sampling) as session:
            first = await ask(session)

        assert isinstance(first, InputRequiredResult)
        _key, request = outstanding(first)
        assert isinstance(request, CreateMessageRequest)

    async def test_the_answered_retry_completes_each_turn_and_preserves_history(self) -> None:
        server = MCPServer(Agent("borrower"), client_model=True, sessions=True)

        async with connect_modern(server, sampling_callback=declares_sampling) as session:
            first = await ask(session, "first question")
            assert isinstance(first, InputRequiredResult)
            first_result = await answer(session, first, completed("first answer"), message="first question")
            assert not isinstance(first_result, InputRequiredResult)
            assert first_result.is_error is False
            assert first_text(first_result) == "first answer"

            conversation = handle_of(first_result)
            second = await ask(session, "second question", conversation=conversation)
            assert isinstance(second, InputRequiredResult)
            _, request = outstanding(second)
            assert isinstance(request, CreateMessageRequest)
            assert request.params is not None
            assert request.params.messages == [
                text_message("user", "first question"),
                text_message("assistant", "first answer"),
                text_message("user", "second question"),
            ]
            second_result = await answer(
                session, second, completed("second answer"), message="second question", conversation=conversation
            )

        assert not isinstance(second_result, InputRequiredResult)
        assert second_result.is_error is False
        assert first_text(second_result) == "second answer"


@pytest.mark.asyncio
class TestACompletionThisAgentCannotUse:
    """A borrowed model that answers with something unusable must fail loudly."""

    async def test_a_completion_with_no_text_block_is_refused_rather_than_read_as_silence(self) -> None:
        picture = CreateMessageResult(
            role="assistant",
            content=ImageContent(type="image", data="aGk=", mimeType="image/png"),
            model="caller-model-v1",
        )

        async with connect_modern(borrowing(), raise_exceptions=False, sampling_callback=declares_sampling) as session:
            first = await ask(session)
            assert isinstance(first, InputRequiredResult)
            final = await answer(session, first, picture)

        assert not isinstance(final, InputRequiredResult)
        assert final.is_error is True
        assert "carried no text" in first_text(final)
        assert "image" in first_text(final), "the failure does not say what the peer sent instead"

    async def test_an_empty_text_block_is_an_answer_and_is_kept(self) -> None:
        """A model is allowed to say nothing; that is not the same as sending no text."""
        async with connect_modern(borrowing(), raise_exceptions=False, sampling_callback=declares_sampling) as session:
            first = await ask(session)
            assert isinstance(first, InputRequiredResult)
            final = await answer(session, first, completed(""))

        assert not isinstance(final, InputRequiredResult)
        assert final.is_error is False
        assert first_text(final) == ""


@pytest.mark.asyncio
class TestItIsADecision:
    async def test_a_server_that_did_not_enable_it_never_asks(
        self, sampling_callback: SamplingFnT, sampling_requests: list[CreateMessageRequestParams]
    ) -> None:
        """The default: the agent's own model answers, and the client is not touched."""
        server = MCPServer(greeter("my own answer", name="own-model"))

        async with connect(server, sampling_callback=sampling_callback) as session:
            result = await ask(session, "hi")

        assert isinstance(result, CallToolResult)
        assert result.is_error is False
        assert first_text(result) == "my own answer"
        assert sampling_requests == [], "a server that never enabled sampling asked for a completion"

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

    async def test_an_agent_with_a_model_of_its_own_falls_back_to_it(self) -> None:
        """Having one *is* the fallback: a deployment holding a model would rather serve than fail."""
        server = borrowing(config=TestConfig("my own answer"))

        async with connect(server, raise_exceptions=False) as session:
            result = await session.call_tool("ask", {"message": "hi"})

        assert result.is_error is False
        assert first_text(result) == "my own answer"

    async def test_a_turn_needing_tools_refuses_rather_than_losing_them(
        self, sampling_callback: SamplingFnT, sampling_requests: list[CreateMessageRequestParams]
    ) -> None:
        """An agent whose tools silently vanished would answer as though it had none."""
        server = MCPServer(Agent("borrower", tools=[look_up]), client_model=True)

        async with connect(server, raise_exceptions=False, sampling_callback=sampling_callback) as session:
            result = await ask(session, "hi")

        assert isinstance(result, CallToolResult)
        assert result.is_error is True
        assert "cannot borrow the calling client's model" in first_text(result)
        assert sampling_requests == []


@pytest.mark.asyncio
async def test_the_sdk_s_deprecation_warning_reaches_the_operator(sampling_callback: SamplingFnT) -> None:
    """MCP deprecated sampling in 2026-07-28 (SEP-2577), and AG2 does not suppress the SDK's warning."""
    with pytest.warns(MCPDeprecationWarning, match="sampling capability is deprecated"):
        async with connect(borrowing(), sampling_callback=sampling_callback) as session:
            result = await ask(session, "think about it")

    assert isinstance(result, CallToolResult)
    assert result.is_error is False


def look_up(query: str) -> str:
    """Look something up."""
    return "found"


def text_message(role: Literal["user", "assistant"], text: str) -> SamplingMessage:
    return SamplingMessage(role=role, content=TextContent(type="text", text=text))
