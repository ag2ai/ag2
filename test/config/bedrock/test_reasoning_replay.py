# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import base64
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from fast_depends.pydantic import PydanticSerializer

from ag2 import Agent, Context, MemoryStream, ToolResult
from ag2.config.bedrock.events import BedrockReasoningEvent
from ag2.config.bedrock.mappers import convert_messages
from ag2.events import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.policies.sliding_window import SlidingWindowPolicy
from test.config.bedrock._helpers import FakeBedrock, make_converse_response


def get_weather(city: str) -> str:
    return "sunny"


class TwoStep(FakeBedrock):
    """First call: reasoning + toolUse; second call: final text answer."""

    async def _converse(self, request: web.Request) -> web.StreamResponse:
        await self._record(request)
        if len(self.requests) == 1:
            return web.json_response(self.response)
        return web.json_response(make_converse_response(content=[{"text": "Sunny."}]))


async def _run_two_step(fake: TwoStep) -> list[dict]:
    async with TestServer(fake.app()) as server:
        fake.url = str(server.make_url("")).rstrip("/")
        await Agent("a", config=fake.config(), tools=[get_weather]).ask("Weather in Paris?")
        return list(fake.requests[1].body["messages"])


@pytest.mark.asyncio
async def test_non_streaming_reasoning_with_signature_is_replayed() -> None:
    fake = TwoStep()
    fake.response = make_converse_response(
        stop_reason="tool_use",
        content=[
            {"reasoningContent": {"reasoningText": {"text": "I should call the tool.", "signature": "sig-abc"}}},
            {"toolUse": {"toolUseId": "tu_1", "name": "get_weather", "input": {"city": "Paris"}}},
        ],
    )

    messages = await _run_two_step(fake)

    assert messages[1] == {
        "role": "assistant",
        "content": [
            {"reasoningContent": {"reasoningText": {"text": "I should call the tool.", "signature": "sig-abc"}}},
            {"toolUse": {"toolUseId": "tu_1", "name": "get_weather", "input": {"city": "Paris"}}},
        ],
    }


@pytest.mark.asyncio
async def test_non_streaming_redacted_content_is_replayed() -> None:
    fake = TwoStep()
    fake.response = make_converse_response(
        stop_reason="tool_use",
        content=[
            {"reasoningContent": {"redactedContent": base64.b64encode(b"redacted-bytes").decode()}},
            {"toolUse": {"toolUseId": "tu_1", "name": "get_weather", "input": {"city": "Paris"}}},
        ],
    )

    messages = await _run_two_step(fake)

    assert messages[1] == {
        "role": "assistant",
        "content": [
            {"reasoningContent": {"redactedContent": base64.b64encode(b"redacted-bytes").decode()}},
            {"toolUse": {"toolUseId": "tu_1", "name": "get_weather", "input": {"city": "Paris"}}},
        ],
    }


class StreamingTwoStep(FakeBedrock):
    async def _converse_stream(self, request: web.Request) -> web.StreamResponse:
        if self.requests:
            self.stream_events = [
                ("messageStart", {"role": "assistant"}),
                ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "Sunny."}}),
                ("contentBlockStop", {"contentBlockIndex": 0}),
                ("messageStop", {"stopReason": "end_turn"}),
            ]
        return await super()._converse_stream(request)


@pytest.mark.asyncio
async def test_streaming_reasoning_deltas_are_replayed_in_block_order() -> None:
    fake = StreamingTwoStep()
    signed = [{"text": "I should "}, {"text": "call it."}, {"signature": "sig-"}, {"signature": "abc"}]
    redacted = [{"redactedContent": "YWJjZA=="}, {"redactedContent": "ZWY="}]
    fake.stream_events = [
        ("messageStart", {"role": "assistant"}),
        # The first block has no stop event. It must still be replayed first.
        *[("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": delta}}) for delta in signed],
        *[("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"reasoningContent": delta}}) for delta in redacted],
        ("contentBlockStop", {"contentBlockIndex": 1}),
        (
            "contentBlockStart",
            {"contentBlockIndex": 2, "start": {"toolUse": {"toolUseId": "tu_1", "name": "get_weather"}}},
        ),
        ("contentBlockDelta", {"contentBlockIndex": 2, "delta": {"toolUse": {"input": '{"city": "Paris"}'}}}),
        ("contentBlockStop", {"contentBlockIndex": 2}),
        ("messageStop", {"stopReason": "tool_use"}),
    ]

    stream = MemoryStream()
    async with TestServer(fake.app()) as server:
        fake.url = str(server.make_url("")).rstrip("/")
        config = fake.config(
            streaming=True, additional_model_request_fields={"thinking": {"type": "enabled", "budget_tokens": 2000}}
        )
        await Agent("a", config=config, tools=[get_weather]).ask("Weather in Paris?", stream=stream)

    assert await stream.history.where(BedrockReasoningEvent).all() == [
        BedrockReasoningEvent([
            {"reasoningText": {"text": "I should call it.", "signature": "sig-abc"}},
            {"redactedContent": b"abcdef"},
        ])
    ]
    _, follow_up = fake.requests
    _, assistant, tool_result = follow_up.body["messages"]
    assert assistant == {
        "role": "assistant",
        "content": [
            {"reasoningContent": {"reasoningText": {"text": "I should call it.", "signature": "sig-abc"}}},
            {"reasoningContent": {"redactedContent": "YWJjZGVm"}},
            {"toolUse": {"toolUseId": "tu_1", "name": "get_weather", "input": {"city": "Paris"}}},
        ],
    }
    assert tool_result == {
        "role": "user",
        "content": [{"toolResult": {"toolUseId": "tu_1", "content": [{"text": "sunny"}]}}],
    }


def _response_with_tool_call() -> ModelResponse:
    return ModelResponse(
        message=ModelMessage("Sunny."),
        tool_calls=ToolCallsEvent(
            calls=[ToolCallEvent(id="tu_1", name="get_weather", arguments='{"city": "Paris"}')],
        ),
    )


def _matching_tool_result() -> ToolResultsEvent:
    return ToolResultsEvent(
        results=[
            ToolResultEvent(
                parent_id="tu_1",
                name="get_weather",
                result=ToolResult("sunny"),
            )
        ],
    )


def test_convert_messages_puts_reasoning_block_first() -> None:
    result = convert_messages(
        [
            ModelRequest([TextInput("Weather in Paris?")]),
            BedrockReasoningEvent([{"reasoningText": {"text": "I should call the tool.", "signature": "sig-abc"}}]),
            _response_with_tool_call(),
            _matching_tool_result(),
        ],
        PydanticSerializer(),
    )

    assert result == [
        {"role": "user", "content": [{"text": "Weather in Paris?"}]},
        {
            "role": "assistant",
            "content": [
                {"reasoningContent": {"reasoningText": {"text": "I should call the tool.", "signature": "sig-abc"}}},
                {"text": "Sunny."},
                {"toolUse": {"toolUseId": "tu_1", "name": "get_weather", "input": {"city": "Paris"}}},
            ],
        },
        {
            "role": "user",
            "content": [{"toolResult": {"toolUseId": "tu_1", "content": [{"text": "sunny"}]}}],
        },
    ]


def test_convert_messages_replays_redacted_content() -> None:
    result = convert_messages(
        [
            ModelRequest([TextInput("Weather in Paris?")]),
            BedrockReasoningEvent([{"redactedContent": b"redacted-bytes"}]),
            _response_with_tool_call(),
            _matching_tool_result(),
        ],
        PydanticSerializer(),
    )

    [_, turn, _] = result
    assert turn == {
        "role": "assistant",
        "content": [
            {"reasoningContent": {"redactedContent": b"redacted-bytes"}},
            {"text": "Sunny."},
            {"toolUse": {"toolUseId": "tu_1", "name": "get_weather", "input": {"city": "Paris"}}},
        ],
    }


@pytest.mark.asyncio
async def test_trimmed_history_does_not_replay_incomplete_reasoning_turn(context: Context) -> None:
    events = [
        ModelRequest([TextInput("Weather in Paris?")]),
        _reasoning_event(),
        _response_with_tool_call(),
        _matching_tool_result(),
        ModelRequest([TextInput("And tomorrow?")]),
    ]

    _, retained = await SlidingWindowPolicy(max_events=3).apply([], events, context)

    assert convert_messages(retained, PydanticSerializer()) == [
        {"role": "user", "content": [{"text": "And tomorrow?"}]}
    ]


@pytest.mark.asyncio
async def test_history_window_widens_to_keep_the_current_tool_turn(context: Context) -> None:
    tool_turn = [
        _reasoning_event(),
        _response_with_tool_call(),
        _matching_tool_result(),
    ]
    events = [ModelRequest([TextInput("Weather in Paris?")]), *tool_turn]

    _, retained = await SlidingWindowPolicy(max_events=2).apply([], events, context)

    assert retained == tool_turn


def _reasoning_event() -> BedrockReasoningEvent:
    return BedrockReasoningEvent([
        {"reasoningText": {"text": "I should call the tool.", "signature": "sig-abc"}},
        {"redactedContent": b"redacted-bytes"},
    ])


def test_reasoning_event_round_trips_serialization() -> None:
    event = _reasoning_event()

    assert BedrockReasoningEvent.from_dict(json.loads(json.dumps(event.to_dict()))) == event
