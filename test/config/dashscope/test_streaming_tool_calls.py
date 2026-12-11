# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncIterator
from functools import partial
from typing import cast
from unittest.mock import AsyncMock, patch

import pytest
from dashscope import AioMultiModalConversation
from dashscope.api_entities.dashscope_response import DashScopeAPIResponse, MultiModalConversationResponse
from fast_depends.pydantic import PydanticSerializer

from ag2 import Context, MemoryStream
from ag2.config import DashScopeConfig
from ag2.events import BaseEvent, ModelRequest, ToolCallEvent


def _response(tool_calls: list[dict] | None, finish_reason: str | None = None) -> MultiModalConversationResponse:
    message: dict = {"role": "assistant", "content": ""}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    choice: dict = {"message": message}
    if finish_reason:
        choice["finish_reason"] = finish_reason
    return cast(
        MultiModalConversationResponse,
        MultiModalConversationResponse.from_api_response(
            DashScopeAPIResponse(
                status_code=200,
                request_id="offline",
                code="",
                message="",
                output={"choices": [choice]},
                usage={"input_tokens": 10, "output_tokens": 6, "total_tokens": 16},
            ),
        ),
    )


def _tool_call(call_id: str | None, name: str | None, arguments: str) -> dict:
    entry: dict = {"function": {"arguments": arguments}}
    if call_id is not None:
        entry["id"] = call_id
    if name is not None:
        entry["function"]["name"] = name
    return entry


async def _stream_split_call() -> AsyncIterator[MultiModalConversationResponse]:
    yield _response([_tool_call("call_1", "get_weather", '{"city": "')])
    yield _response([_tool_call("call_1", "get_weather", 'Tokyo"}')], finish_reason="tool_calls")


async def _stream_fragment_without_id() -> AsyncIterator[MultiModalConversationResponse]:
    yield _response([_tool_call("call_1", "get_weather", '{"city": "')])
    yield _response([_tool_call(None, None, 'Tokyo"}')], finish_reason="tool_calls")


async def _stream_two_calls() -> AsyncIterator[MultiModalConversationResponse]:
    yield _response([
        _tool_call("call_1", "get_weather", '{"city": "'),
        _tool_call("call_2", "get_time", '{"zone": "'),
    ])
    yield _response(
        [
            _tool_call("call_1", "get_weather", 'Tokyo"}'),
            _tool_call("call_2", "get_time", 'UTC"}'),
        ],
        finish_reason="tool_calls",
    )


async def _record_event(events: list[BaseEvent], event: BaseEvent) -> None:
    events.append(event)


@pytest.fixture
def captured_context() -> tuple[Context, list[BaseEvent]]:
    stream = MemoryStream()
    events: list[BaseEvent] = []
    stream.subscribe(partial(_record_event, events))
    return Context(stream=stream), events


async def _stream_client(
    stream_fn: AsyncIterator[MultiModalConversationResponse],
    context: Context,
):
    client = DashScopeConfig(model="qwen-vl-max", api_key="offline", streaming=True).create()

    with patch.object(AioMultiModalConversation, "call", AsyncMock(return_value=stream_fn)):
        return await client(
            [ModelRequest.ensure_request(["Weather in Tokyo?"])],
            context,
            tools=(),
            response_schema=None,
            serializer=PydanticSerializer(),
        )


@pytest.mark.asyncio
async def test_streaming_tool_call_arguments_accumulated(captured_context: tuple[Context, list[BaseEvent]]) -> None:
    context, _ = captured_context

    response = await _stream_client(_stream_split_call(), context)

    assert response.tool_calls.calls == [ToolCallEvent(id="call_1", name="get_weather", arguments='{"city": "Tokyo"}')]


@pytest.mark.asyncio
async def test_streaming_tool_call_fragment_without_id(captured_context: tuple[Context, list[BaseEvent]]) -> None:
    context, _ = captured_context

    response = await _stream_client(_stream_fragment_without_id(), context)

    assert response.tool_calls.calls == [ToolCallEvent(id="call_1", name="get_weather", arguments='{"city": "Tokyo"}')]


@pytest.mark.asyncio
async def test_streaming_multiple_tool_calls_accumulated_separately(
    captured_context: tuple[Context, list[BaseEvent]],
) -> None:
    context, _ = captured_context

    response = await _stream_client(_stream_two_calls(), context)

    assert response.tool_calls.calls == [
        ToolCallEvent(id="call_1", name="get_weather", arguments='{"city": "Tokyo"}'),
        ToolCallEvent(id="call_2", name="get_time", arguments='{"zone": "UTC"}'),
    ]
