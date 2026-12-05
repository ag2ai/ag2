# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import base64

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from fast_depends.use import SerializerCls

from ag2 import Agent, ToolResult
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
from ag2.events._serialization import deserialize_value, serialize_value
from test.config.bedrock._helpers import FakeBedrock, ask, make_converse_response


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
        return fake.requests[1].body["messages"]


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


@pytest.mark.asyncio
async def test_streaming_split_reasoning_deltas_accumulate(bedrock: FakeBedrock) -> None:
    bedrock.stream_events = [
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "I should "}}}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "call it."}}}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": {"signature": "sig-"}}}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": {"signature": "abc"}}}),
        ("contentBlockStop", {"contentBlockIndex": 0}),
        (
            "contentBlockStart",
            {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "tu_1", "name": "get_weather"}}},
        ),
        ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"city": "Paris"}'}}}),
        ("contentBlockStop", {"contentBlockIndex": 1}),
        ("messageStop", {"stopReason": "tool_use"}),
    ]

    _, events = await ask(bedrock.config(streaming=True))

    [reasoning] = [event for event in events if isinstance(event, BedrockReasoningEvent)]
    assert reasoning == BedrockReasoningEvent(text="I should call it.", signature="sig-abc")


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
            BedrockReasoningEvent(text="I should call the tool.", signature="sig-abc"),
            _response_with_tool_call(),
            _matching_tool_result(),
        ],
        SerializerCls,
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
            BedrockReasoningEvent(redacted_content=b"redacted-bytes"),
            _response_with_tool_call(),
            _matching_tool_result(),
        ],
        SerializerCls,
    )

    [_, turn, _] = result
    assert turn["content"][0] == {"reasoningContent": {"redactedContent": b"redacted-bytes"}}


def test_reasoning_event_round_trips_serialization() -> None:
    event = BedrockReasoningEvent(text="thinking", signature="sig-abc", redacted_content=b"redacted-bytes")

    assert deserialize_value(serialize_value(event)) == event
