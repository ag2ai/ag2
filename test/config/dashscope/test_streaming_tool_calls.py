# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncIterator, Sequence
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from dashscope import AioMultiModalConversation
from dashscope.api_entities.dashscope_response import DashScopeAPIResponse, MultiModalConversationResponse
from fast_depends.pydantic import PydanticSerializer

from ag2 import Context
from ag2.config import DashScopeConfig
from ag2.events import ModelRequest, ModelResponse, ToolCallEvent, ToolCallsEvent


def _response(tool_calls: list[dict[str, Any]], finish_reason: str) -> MultiModalConversationResponse:
    return cast(
        MultiModalConversationResponse,
        MultiModalConversationResponse.from_api_response(
            DashScopeAPIResponse(
                status_code=200,
                request_id="offline",
                code="",
                message="",
                output={
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "", "tool_calls": tool_calls},
                            "finish_reason": finish_reason,
                        }
                    ]
                },
                usage={"input_tokens": 10, "output_tokens": 6, "total_tokens": 16},
            ),
        ),
    )


def _tool_call(
    arguments: str,
    *,
    index: int | None = None,
    call_id: str = "",
    name: str | None = None,
) -> dict[str, Any]:
    function = {"arguments": arguments}
    if name is not None:
        function["name"] = name
    entry: dict[str, Any] = {"id": call_id, "type": "function", "function": function}
    if index is not None:
        entry["index"] = index
    return entry


async def _stream_responses(fragments: Sequence[dict[str, Any]]) -> AsyncIterator[MultiModalConversationResponse]:
    for fragment in fragments:
        yield _response([fragment], finish_reason="null")
    yield _response([], finish_reason="tool_calls")


async def _stream_client(fragments: Sequence[dict[str, Any]], context: Context) -> ModelResponse:
    client = DashScopeConfig(model="qwen3-vl-plus", api_key="offline", streaming=True).create()

    with patch.object(AioMultiModalConversation, "call", AsyncMock(return_value=_stream_responses(fragments))):
        return await client(
            [ModelRequest.ensure_request(["Weather in Tokyo and time in UTC?"])],
            context,
            tools=(),
            response_schema=None,
            serializer=PydanticSerializer(),
        )


@pytest.mark.asyncio
class TestStreamingToolCalls:
    @pytest.mark.parametrize("interleaved", [False, True], ids=["sequential", "interleaved"])
    async def test_indexed_fragments(self, context: Context, interleaved: bool) -> None:
        # qwen3-vl-plus sends an ID and name only on the first fragment of each call.
        weather_start = _tool_call("", index=0, call_id="call_1", name="get_weather")
        time_start = _tool_call("", index=1, call_id="call_2", name="get_time")
        weather_args = [_tool_call(part, index=0) for part in ('{"city": "', "Tok", "yo", "", '"', "}")]
        time_args = [_tool_call(part, index=1) for part in ('{"zone": "', "UTC", '"', "}")]
        fragments = (
            [weather_start, time_start, *weather_args, *time_args]
            if interleaved
            else [weather_start, *weather_args, time_start, *time_args]
        )

        response = await _stream_client(fragments, context)

        assert response.tool_calls == ToolCallsEvent([
            ToolCallEvent(id="call_1", name="get_weather", arguments='{"city": "Tokyo"}'),
            ToolCallEvent(id="call_2", name="get_time", arguments='{"zone": "UTC"}'),
        ])

    async def test_explicit_id_without_index_keeps_first_name(self, context: Context) -> None:
        response = await _stream_client(
            [
                _tool_call('{"city": "', call_id="call_1", name="get_weather"),
                _tool_call('Tokyo"}', call_id="call_1", name="other_tool"),
            ],
            context,
        )

        assert response.tool_calls == ToolCallsEvent([
            ToolCallEvent(id="call_1", name="get_weather", arguments='{"city": "Tokyo"}')
        ])

    @pytest.mark.parametrize("index", [None, 1], ids=["missing", "unknown"])
    async def test_rejects_unidentifiable_fragment(self, context: Context, index: int | None) -> None:
        with pytest.raises(RuntimeError, match="without an ID or a known index"):
            await _stream_client(
                [
                    _tool_call("", index=0, call_id="call_1", name="get_weather"),
                    _tool_call('{"city": "Tokyo"}', index=index),
                ],
                context,
            )

    async def test_rejects_call_without_name(self, context: Context) -> None:
        with pytest.raises(RuntimeError, match="without a name"):
            await _stream_client([_tool_call("{}", index=0, call_id="call_1")], context)
