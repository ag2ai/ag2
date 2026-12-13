# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from functools import partial

import dashscope
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from dashscope.legacy_1x.api_entities.aio_session import close_shared_aio_session
from dashscope.types import ToolCall, ToolCallFunction
from fast_depends.pydantic import PydanticSerializer

from ag2 import Context
from ag2.config import DashScopeConfig
from ag2.events import ModelRequest
from ag2.tools import tool


@tool
def get_weather(city: str) -> str:
    """Get weather for a city."""
    raise AssertionError("This test only decodes tool calls")


@tool
def get_time(zone: str) -> str:
    """Get the time in a timezone."""
    raise AssertionError("This test only decodes tool calls")


def _tool_delta(index: int, arguments: str, *, call_id: str = "", name: str | None = None) -> ToolCall:
    function = ToolCallFunction(arguments=arguments)
    if name is not None:
        function.name = name
    return ToolCall(index=index, id=call_id, type="function", function=function)


def _sse_chunk(event_id: int, delta: ToolCall | None) -> str:
    message: dict[str, object] = {"role": "assistant", "content": []}
    if delta is not None:
        message["tool_calls"] = [delta.model_dump(exclude_unset=True)]
    choice = {"message": message, "finish_reason": "tool_calls" if delta is None else "null"}
    payload = {"request_id": "offline", "output": {"choices": [choice]}}
    return f"id:{event_id}\nevent:result\ndata: {json.dumps(payload)}\n\n"


async def _replay_sse(request: web.Request, *, body: str) -> web.Response:
    assert request.headers.get("X-DashScope-SSE") == "enable"
    return web.Response(text=body, content_type="text/event-stream")


@pytest.mark.asyncio
@pytest.mark.parametrize("interleaved", [False, True], ids=["sequential", "interleaved"])
async def test_streams_tool_arguments_by_call_index(context: Context, interleaved: bool) -> None:
    # qwen3-vl-plus sends an empty ID and no name on argument continuations.
    weather_start = _tool_delta(0, "", call_id="call_1", name="get_weather")
    time_start = _tool_delta(1, "", call_id="call_2", name="get_time")
    weather_args = [_tool_delta(0, '{"city": "'), _tool_delta(0, 'Tokyo"}')]
    time_args = [_tool_delta(1, '{"zone": "'), _tool_delta(1, 'UTC"}')]
    deltas = (
        [weather_start, time_start, *weather_args, *time_args]
        if interleaved
        else [weather_start, *weather_args, time_start, *time_args]
    )
    body = "".join(_sse_chunk(event_id, delta) for event_id, delta in enumerate([*deltas, None], start=1))

    server_app = web.Application()
    server_app.router.add_post(
        "/api/v1/services/aigc/multimodal-generation/generation",
        partial(_replay_sse, body=body),
    )
    tools = [*await get_weather.schemas(context), *await get_time.schemas(context)]
    original_base_url = dashscope.base_http_api_url
    async with TestServer(server_app) as server:
        client = DashScopeConfig(
            model="qwen3-vl-plus",
            api_key="offline",
            base_url=str(server.make_url("/api/v1")),
            streaming=True,
        ).create()
        try:
            response = await client(
                [ModelRequest.ensure_request(["Weather in Tokyo and time in UTC?"])],
                context,
                tools=tools,
                response_schema=None,
                serializer=PydanticSerializer(),
            )
        finally:
            dashscope.base_http_api_url = original_base_url
            await close_shared_aio_session()

    assert [(call.id, call.name, call.serialized_arguments) for call in response.tool_calls.calls] == [
        ("call_1", "get_weather", {"city": "Tokyo"}),
        ("call_2", "get_time", {"zone": "UTC"}),
    ]
