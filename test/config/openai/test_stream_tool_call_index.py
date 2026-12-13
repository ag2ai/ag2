# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Assemble streamed tool calls with or without an index."""

import json
from functools import partial
from typing import Any

import httpx2
import pytest
from dirty_equals import IsPartialDict, IsStr
from fast_depends.use import SerializerCls

from ag2 import Agent, Context, MemoryStream
from ag2.config.openai import OpenAIClient
from ag2.events import ModelMessage, ModelResponse, ToolCallEvent, ToolCallsEvent
from ag2.testing import TestConfig, TrackingConfig

from ._helpers import ask_client, completion_chunk, completion_sse


def _tool_delta(
    arguments: str,
    *,
    index: int | None = None,
    call_id: str | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    function: dict[str, Any] = {"arguments": arguments}
    if name is not None:
        function["name"] = name
    call: dict[str, Any] = {"function": function}
    if index is not None:
        call["index"] = index
    if call_id is not None:
        call["id"] = call_id
        call["type"] = "function"
    return completion_chunk({"tool_calls": [call]})


def _stream_response(
    request: httpx2.Request, *, body: bytes, bodies: list[dict[str, Any]] | None = None
) -> httpx2.Response:
    if bodies is not None:
        bodies.append(json.loads(request.content))
    return httpx2.Response(200, content=body, headers={"content-type": "text/event-stream"})


async def _complete(chunks: list[dict[str, Any]]) -> ModelResponse:
    body = completion_sse([*chunks, completion_chunk({}, "tool_calls")])
    transport = httpx2.MockTransport(partial(_stream_response, body=body))
    async with httpx2.AsyncClient(transport=transport) as http_client:
        client = OpenAIClient(
            api_key="test",
            http_client=http_client,
            create_options={"model": "test-model", "stream": True},
        )
        return await ask_client(client)


@pytest.mark.asyncio
class TestStreamedToolCalls:
    async def test_indexed_argument_fragments_assemble_per_call(self) -> None:
        result = await _complete([
            _tool_delta("", index=0, call_id="call_a", name="get_weather"),
            _tool_delta('{"ci', index=0),
            _tool_delta('ty": "Paris"}', index=0),
            _tool_delta("", index=1, call_id="call_b", name="get_time"),
            _tool_delta('{"tz": ', index=1),
            _tool_delta('"UTC"}', index=1),
        ])

        assert result.tool_calls == ToolCallsEvent([
            ToolCallEvent(id="call_a", name="get_weather", arguments='{"city": "Paris"}'),
            ToolCallEvent(id="call_b", name="get_time", arguments='{"tz": "UTC"}'),
        ])

    async def test_interleaved_indexed_fragments_go_to_their_own_call(self) -> None:
        result = await _complete([
            _tool_delta("", index=0, call_id="call_a", name="get_weather"),
            _tool_delta("", index=1, call_id="call_b", name="get_time"),
            _tool_delta('{"city": ', index=0),
            _tool_delta('{"tz": ', index=1),
            _tool_delta('"Paris"}', index=0),
            _tool_delta('"UTC"}', index=1),
        ])

        assert result.tool_calls == ToolCallsEvent([
            ToolCallEvent(id="call_a", name="get_weather", arguments='{"city": "Paris"}'),
            ToolCallEvent(id="call_b", name="get_time", arguments='{"tz": "UTC"}'),
        ])

    async def test_parallel_calls_without_index_stay_separate(self) -> None:
        # Gemini's OpenAI-compatible endpoint can send each call whole, without an index.
        result = await _complete([
            _tool_delta('{"city": "Paris"}', call_id="call_a", name="get_weather"),
            _tool_delta('{"tz": "UTC"}', call_id="call_b", name="get_time"),
        ])

        assert result.tool_calls == ToolCallsEvent([
            ToolCallEvent(id="call_a", name="get_weather", arguments='{"city": "Paris"}'),
            ToolCallEvent(id="call_b", name="get_time", arguments='{"tz": "UTC"}'),
        ])

    async def test_argument_fragments_without_index_join_the_last_call(self) -> None:
        result = await _complete([
            _tool_delta('{"city": ', call_id="call_a", name="get_weather"),
            _tool_delta('"Paris"}'),
        ])

        assert result.tool_calls == ToolCallsEvent([
            ToolCallEvent(id="call_a", name="get_weather", arguments='{"city": "Paris"}'),
        ])

    async def test_first_delta_at_index_one(self) -> None:
        result = await _complete([
            _tool_delta("", index=1, call_id="call_b", name="get_time"),
            _tool_delta('{"tz": "UTC"}', index=1),
        ])

        assert result.tool_calls == ToolCallsEvent([
            ToolCallEvent(id="call_b", name="get_time", arguments='{"tz": "UTC"}'),
        ])

    async def test_missing_middle_index(self) -> None:
        result = await _complete([
            _tool_delta("", index=0, call_id="call_a", name="get_weather"),
            _tool_delta('{"city": "Paris"}', index=0),
            _tool_delta("", index=2, call_id="call_c", name="get_time"),
            _tool_delta('{"tz": "UTC"}', index=2),
        ])

        assert result.tool_calls == ToolCallsEvent([
            ToolCallEvent(id="call_a", name="get_weather", arguments='{"city": "Paris"}'),
            ToolCallEvent(id="call_c", name="get_time", arguments='{"tz": "UTC"}'),
        ])

    async def test_bare_index_delta_emits_no_call(self) -> None:
        result = await _complete([completion_chunk({"tool_calls": [{"index": 0}]})])

        assert result.tool_calls == ToolCallsEvent([])

    async def test_bare_index_delta_can_be_completed_later(self) -> None:
        result = await _complete([
            completion_chunk({"tool_calls": [{"index": 0}]}),
            _tool_delta('{"tz": "UTC"}', index=0, call_id="call_a", name="get_time"),
        ])

        assert result.tool_calls == ToolCallsEvent([
            ToolCallEvent(id="call_a", name="get_time", arguments='{"tz": "UTC"}'),
        ])

    async def test_whole_tool_calls_that_all_use_index_zero_stay_separate(self) -> None:
        result = await _complete([
            _tool_delta('{"city": "Paris"}', index=0, call_id="call_1", name="get_weather"),
            _tool_delta('{"city": "Rome"}', index=0, call_id="call_2", name="get_weather"),
        ])

        assert result.tool_calls == ToolCallsEvent([
            ToolCallEvent(id="call_1", name="get_weather", arguments='{"city": "Paris"}'),
            ToolCallEvent(id="call_2", name="get_weather", arguments='{"city": "Rome"}'),
        ])


def get_weather(city: str) -> str:
    return f"Sunny in {city}"


@pytest.mark.asyncio
async def test_openai_request_replays_agent_tool_error_after_malformed_arguments() -> None:
    arguments = '{"city": "Par'
    call = ToolCallEvent(id="call_a", name="get_weather", arguments=arguments)
    config = TrackingConfig(TestConfig(call, "Retry received.", raise_tool_errors=False))
    agent = Agent("assistant", config=config, tools=[get_weather])

    await agent.ask("Weather in Paris?")

    _, retry = config.calls
    bodies: list[dict[str, Any]] = []
    body = completion_sse([completion_chunk({"content": "Retry received."}, "stop")])
    transport = httpx2.MockTransport(partial(_stream_response, body=body, bodies=bodies))
    async with httpx2.AsyncClient(transport=transport) as http_client:
        client = OpenAIClient(
            api_key="test",
            http_client=http_client,
            create_options={"model": "test-model", "stream": True},
        )
        response = await client(
            messages=retry.messages,
            context=Context(stream=MemoryStream()),
            tools=retry.tools,
            response_schema=None,
            serializer=SerializerCls,
        )

    assert response.message == ModelMessage("Retry received.")
    [request] = bodies
    assert request["messages"][-2:] == [
        IsPartialDict({
            "role": "assistant",
            "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": arguments}},
            ],
        }),
        {"role": "tool", "tool_call_id": "call_a", "content": IsStr(regex=r"(?s).*JSONDecodeError:.*")},
    ]
