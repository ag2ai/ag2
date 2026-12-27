# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from dashscope.types import ToolCall, ToolCallFunction
from dirty_equals import IsPartialDict

from ag2 import Context, tool
from ag2.events import ModelResponse, ToolCallEvent, ToolCallsEvent, Usage
from test.config.dashscope._helpers import ask, payload, serve


@tool
def get_weather(city: str) -> str:
    """Get weather for a city."""
    raise AssertionError("This test only decodes tool calls")


@tool
def get_time(zone: str) -> str:
    """Get the time in a timezone."""
    raise AssertionError("This test only decodes tool calls")


def _tool_delta(index: int, arguments: str, *, call_id: str = "", name: str | None = None) -> dict[str, object]:
    function = ToolCallFunction(arguments=arguments)
    if name is not None:
        function.name = name
    delta = ToolCall(index=index, id=call_id, type="function", function=function)
    return payload([], tool_calls=[delta.model_dump(exclude_unset=True)], finish_reason="null")


@pytest.mark.asyncio
class TestStreamingToolCalls:
    @pytest.mark.parametrize("interleaved", [False, True], ids=["sequential", "interleaved"])
    async def test_streams_tool_arguments_by_call_index(self, context: Context, interleaved: bool) -> None:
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
        end = payload([], finish_reason="tool_calls", usage={"input_tokens": 30, "output_tokens": 14})
        tools = [*await get_weather.schemas(context), *await get_time.schemas(context)]
        async with serve(*deltas, end, streaming=True) as server:
            response = await ask(
                server.config("qwen3-vl-plus"), context, "Weather in Tokyo and time in UTC?", tools=tools
            )

        assert server.requests == [
            {
                "model": "qwen3-vl-plus",
                "input": {"messages": [{"role": "user", "content": "Weather in Tokyo and time in UTC?"}]},
                "parameters": {
                    "result_format": "message",
                    "incremental_output": True,
                    "tools": [
                        {"type": "function", "function": IsPartialDict({"name": "get_weather"})},
                        {"type": "function", "function": IsPartialDict({"name": "get_time"})},
                    ],
                },
            }
        ]
        assert response == ModelResponse(
            tool_calls=ToolCallsEvent([
                ToolCallEvent("get_weather", id="call_1", arguments='{"city": "Tokyo"}'),
                ToolCallEvent("get_time", id="call_2", arguments='{"zone": "UTC"}'),
            ]),
            usage=Usage(prompt_tokens=30, completion_tokens=14, total_tokens=44),
        )
        assert response.finish_reason == "tool_calls"

    async def test_complete_calls_without_indexes(self, context: Context) -> None:
        calls = [
            {"id": "call_1", "function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}},
            {"id": "call_2", "function": {"name": "now"}},
        ]
        async with serve(payload([], tool_calls=calls, finish_reason="tool_calls"), streaming=True) as server:
            response = await ask(server.config(), context)

        assert response.tool_calls == ToolCallsEvent([
            ToolCallEvent("get_weather", id="call_1", arguments='{"city": "Tokyo"}'),
            ToolCallEvent("now", id="call_2", arguments="{}"),
        ])

    @pytest.mark.parametrize(
        ("delta", "error"),
        [
            pytest.param(_tool_delta(7, "{}"), "without an ID or a known index", id="unknown-index"),
            pytest.param(
                _tool_delta(0, "{}", call_id="call_1"), "tool call 'call_1' without a name", id="missing-name"
            ),
        ],
    )
    async def test_invalid_fragment(self, context: Context, delta: dict[str, object], error: str) -> None:
        async with serve(delta, streaming=True) as server:
            with pytest.raises(RuntimeError, match=error):
                await ask(server.config(), context)
