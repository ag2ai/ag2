# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context
from ag2.events import (
    BaseEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolResultEvent,
    ToolResultsEvent,
    estimated_tokens,
)
from ag2.middleware import TokenLimiter
from ag2.testing import TestConfig, TrackingConfig
from test.middleware._helpers import web_search_round


async def _messages(context: Context, limiter: TokenLimiter, *history: BaseEvent) -> tuple[BaseEvent, ...]:
    # Use the public hook so the history can end in a response, without another user request.
    config = TrackingConfig(TestConfig("done"))
    middleware = limiter(history[-1], context)
    await middleware.on_llm_call(config.create(), history, context)
    [call] = config.calls
    return call.messages


@pytest.mark.parametrize(("tokens", "chars", "invalid"), [(0, 4, "max_tokens"), (1, 0, "chars_per_token")])
def test_rejects_nonpositive_limits(tokens: int, chars: int, invalid: str) -> None:
    with pytest.raises(ValueError, match=f"{invalid} must be greater than 0"):
        TokenLimiter(max_tokens=tokens, chars_per_token=chars)


@pytest.mark.asyncio
class TestTokenLimiter:
    async def test_passes_through_history_within_budget(self, context: Context) -> None:
        history = (ModelRequest([TextInput("hello")]), ModelResponse(ModelMessage("world")))

        assert await _messages(context, TokenLimiter(max_tokens=10_000), *history) == history

    @pytest.mark.parametrize(
        ("prefix", "budget", "latest"),
        [
            pytest.param((ModelRequest([TextInput("keep-me")]),), 20, "keep-me-too", id="keep-first-request"),
            pytest.param((), 10, "keep-me", id="no-initial-request"),
        ],
    )
    async def test_trims_oldest_responses(
        self, context: Context, prefix: tuple[BaseEvent, ...], budget: int, latest: str
    ) -> None:
        limiter = TokenLimiter(max_tokens=budget, chars_per_token=1)
        old = (ModelResponse(ModelMessage("drop-me-1")), ModelResponse(ModelMessage("drop-me-2")))
        last = ModelResponse(ModelMessage(latest))

        assert await _messages(context, limiter, *prefix, *old, last) == (*prefix, last)

    async def test_keeps_latest_response_even_when_it_exceeds_budget(self, context: Context) -> None:
        last = ModelResponse(ModelMessage("too long"))

        assert await _messages(context, TokenLimiter(max_tokens=1), last) == (last,)

    @pytest.mark.parametrize(
        ("prefix", "suffix"),
        [
            pytest.param((ModelRequest([TextInput("turn 1")]),), (ModelRequest([TextInput("turn 2")]),), id="requests"),
            pytest.param((), (), id="no-requests"),
        ],
    )
    async def test_drops_results_when_their_tool_call_is_trimmed(
        self, context: Context, prefix: tuple[BaseEvent, ...], suffix: tuple[BaseEvent, ...]
    ) -> None:
        call = ToolCallEvent(id="tool-call-1", name="lookup", arguments="{}")
        response = ModelResponse(tool_calls=ToolCallsEvent([call]))
        results = ToolResultsEvent([ToolResultEvent.from_call(call, result="ok")])
        answer = ModelResponse(ModelMessage("answer 1"))
        budget = sum(estimated_tokens(event, 1) for event in (*prefix, results, answer, *suffix))
        limiter = TokenLimiter(max_tokens=budget, chars_per_token=1)

        messages = await _messages(context, limiter, *prefix, response, results, answer, *suffix)

        assert messages == (*prefix, answer, *suffix)

    async def test_drops_builtin_call_and_result_when_reasoning_is_trimmed(self, context: Context) -> None:
        first = ModelRequest([TextInput("q")])
        reasoning, *search = web_search_round()
        tail = (ModelResponse(ModelMessage("answer")), ModelRequest([TextInput("next")]))
        # The call and result fit, but the provider also requires the preceding reasoning item.
        budget = sum(estimated_tokens(event, 1) for event in (first, *search, *tail))
        limiter = TokenLimiter(max_tokens=budget, chars_per_token=1)

        messages = await _messages(context, limiter, first, reasoning, *search, *tail)

        assert messages == (first, *tail)
