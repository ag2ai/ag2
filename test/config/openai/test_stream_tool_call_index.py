# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from dirty_equals import IsPartialDict, IsStr

from ag2 import Agent, Context
from ag2.events import ModelMessage, ToolCallEvent, ToolCallsEvent
from ag2.testing import TestConfig, TrackingConfig

from ._helpers import MockAPI, ask_client, chat_config, completion_chunk, completion_sse


def _tool_delta(
    arguments: str, *, index: int | None = None, call_id: str | None = None, name: str | None = None
) -> dict[str, object]:
    function = {"arguments": arguments}
    if name is not None:
        function["name"] = name
    call: dict[str, object] = {"function": function}
    if index is not None:
        call["index"] = index
    if call_id is not None:
        call["id"] = call_id
        call["type"] = "function"
    return completion_chunk({"tool_calls": [call]})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        pytest.param(
            [
                _tool_delta("", index=0, call_id="call_a", name="get_weather"),
                _tool_delta('{"ci', index=0),
                _tool_delta('ty": "Paris"}', index=0),
                _tool_delta("", index=1, call_id="call_b", name="get_time"),
                _tool_delta('{"tz": ', index=1),
                _tool_delta('"UTC"}', index=1),
            ],
            [
                ToolCallEvent(id="call_a", name="get_weather", arguments='{"city": "Paris"}'),
                ToolCallEvent(id="call_b", name="get_time", arguments='{"tz": "UTC"}'),
            ],
            id="indexed",
        ),
        pytest.param(
            [
                _tool_delta("", index=0, call_id="call_a", name="get_weather"),
                _tool_delta("", index=1, call_id="call_b", name="get_time"),
                _tool_delta('{"city": ', index=0),
                _tool_delta('{"tz": ', index=1),
                _tool_delta('"Paris"}', index=0),
                _tool_delta('"UTC"}', index=1),
            ],
            [
                ToolCallEvent(id="call_a", name="get_weather", arguments='{"city": "Paris"}'),
                ToolCallEvent(id="call_b", name="get_time", arguments='{"tz": "UTC"}'),
            ],
            id="interleaved",
        ),
        pytest.param(
            [
                _tool_delta('{"city": "Paris"}', call_id="call_a", name="get_weather"),
                _tool_delta('{"tz": "UTC"}', call_id="call_b", name="get_time"),
            ],
            [
                ToolCallEvent(id="call_a", name="get_weather", arguments='{"city": "Paris"}'),
                ToolCallEvent(id="call_b", name="get_time", arguments='{"tz": "UTC"}'),
            ],
            id="unindexed-parallel",
        ),
        pytest.param(
            [
                _tool_delta('{"city": ', call_id="call_a", name="get_weather"),
                _tool_delta('"Paris"}'),
            ],
            [ToolCallEvent(id="call_a", name="get_weather", arguments='{"city": "Paris"}')],
            id="unindexed-continuation",
        ),
        pytest.param(
            [
                _tool_delta("", index=1, call_id="call_b", name="get_time"),
                _tool_delta('{"tz": "UTC"}', index=1),
            ],
            [ToolCallEvent(id="call_b", name="get_time", arguments='{"tz": "UTC"}')],
            id="missing-first",
        ),
        pytest.param(
            [
                _tool_delta("", index=0, call_id="call_a", name="get_weather"),
                _tool_delta('{"city": "Paris"}', index=0),
                _tool_delta("", index=2, call_id="call_c", name="get_time"),
                _tool_delta('{"tz": "UTC"}', index=2),
            ],
            [
                ToolCallEvent(id="call_a", name="get_weather", arguments='{"city": "Paris"}'),
                ToolCallEvent(id="call_c", name="get_time", arguments='{"tz": "UTC"}'),
            ],
            id="missing-middle",
        ),
        pytest.param([completion_chunk({"tool_calls": [{"index": 0}]})], [], id="bare-index"),
        pytest.param(
            [
                completion_chunk({"tool_calls": [{"index": 0}]}),
                _tool_delta('{"tz": "UTC"}', index=0, call_id="call_a", name="get_time"),
            ],
            [ToolCallEvent(id="call_a", name="get_time", arguments='{"tz": "UTC"}')],
            id="bare-then-completed",
        ),
    ],
)
async def test_streamed_tool_call_assembly(
    context: Context, chunks: list[dict[str, object]], expected: list[ToolCallEvent]
) -> None:
    api = MockAPI(completion_sse([*chunks, completion_chunk({}, "tool_calls")]))
    result = await ask_client(chat_config(api, streaming=True).create(), context)
    assert result.tool_calls == ToolCallsEvent(expected)
    assert result.finish_reason == "tool_calls"
    assert result.message is None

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
async def test_openai_request_replays_agent_tool_error_after_malformed_arguments(context: Context) -> None:
    arguments = '{"city": "Par'
    call = ToolCallEvent(id="call_a", name="get_weather", arguments=arguments)
    config = TrackingConfig(TestConfig(call, "Retry received.", raise_tool_errors=False))
    agent = Agent("assistant", config=config, tools=[get_weather])
    reply = await agent.ask("Weather in Paris?")
    assert reply.body == "Retry received."
    _, retry = config.calls
    api = MockAPI(completion_sse([completion_chunk({"content": "Retry received."}, "stop")]))
    result = await ask_client(
        chat_config(api, streaming=True).create(), context, messages=retry.messages, tools=retry.tools
    )
    assert result.message == ModelMessage("Retry received.")
    assert api.body == IsPartialDict({
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": arguments}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_a", "content": IsStr(regex=r"(?s).*JSONDecodeError:.*")},
        ]
    })
