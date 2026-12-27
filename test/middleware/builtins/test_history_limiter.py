# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent, Context, MemoryStream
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
)
from ag2.middleware import HistoryLimiter
from ag2.testing import TestConfig, TrackingConfig
from test.middleware._helpers import web_search_round


def _request(text: str) -> ModelRequest:
    return ModelRequest([TextInput(text)])


def _answer(text: str) -> ModelResponse:
    return ModelResponse(ModelMessage(text))


async def _ask(text: str, *history: BaseEvent, max_events: int) -> tuple[BaseEvent, ...]:
    stream = MemoryStream()
    await stream.history.replace(history)
    config = TrackingConfig(TestConfig("done"))
    agent = Agent("limited", config=config, middleware=[HistoryLimiter(max_events)])

    await agent.ask(text, stream=stream)

    [call] = config.calls
    return call.messages


def test_rejects_nonpositive_limit() -> None:
    with pytest.raises(ValueError, match="max_events must be greater than 0"):
        HistoryLimiter(max_events=0)


@pytest.mark.asyncio
class TestHistoryLimiter:
    async def test_passes_through_short_history(self) -> None:
        assert await _ask("Hi!", max_events=3) == (_request("Hi!"),)

    @pytest.mark.parametrize(
        ("prefix", "limit", "expected"),
        [
            pytest.param((), 3, (_request("turn 1"), _answer("answer 2"), _request("turn 3")), id="keep-first"),
            pytest.param((), 1, (_request("turn 1"),), id="first-only"),
            pytest.param(
                (_answer("answer 0"),),
                3,
                (_request("turn 2"), _answer("answer 2"), _request("turn 3")),
                id="no-initial-request",
            ),
        ],
    )
    async def test_keeps_recent_history_after_initial_request(
        self, prefix: tuple[BaseEvent, ...], limit: int, expected: tuple[BaseEvent, ...]
    ) -> None:
        history = (*prefix, _request("turn 1"), _answer("answer 1"), _request("turn 2"), _answer("answer 2"))

        assert await _ask("turn 3", *history, max_events=limit) == expected

    async def test_drops_results_when_their_tool_call_is_trimmed(self) -> None:
        call = ToolCallEvent(id="tool-call-1", name="lookup", arguments="{}")
        messages = await _ask(
            "turn 2",
            _request("turn 1"),
            ModelResponse(tool_calls=ToolCallsEvent([call])),
            ToolResultsEvent([ToolResultEvent.from_call(call, result="ok")]),
            _answer("answer 1"),
            max_events=4,
        )

        assert messages == (_request("turn 1"), _answer("answer 1"), _request("turn 2"))

    async def test_drops_builtin_call_and_result_when_reasoning_is_trimmed(self) -> None:
        # Providers reject a replayed web_search_call without its reasoning item.
        messages = await _ask("next", _request("q"), *web_search_round(), _answer("answer"), max_events=5)

        assert messages == (_request("q"), _answer("answer"), _request("next"))

    async def test_keeps_intact_builtin_group(self, context: Context) -> None:
        # Exercise the hook directly: ask() would append a request after the builtin result.
        search = web_search_round()
        history = (_request("q"), _answer("old"), *search)
        limiter = HistoryLimiter(max_events=4)(history[-1], context)
        config = TrackingConfig(TestConfig("done"))

        await limiter.on_llm_call(config.create(), history, context)

        [call] = config.calls
        assert call.messages == (_request("q"), *search)
