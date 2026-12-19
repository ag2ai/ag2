# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""With ``n`` > 1 a streamed completion carries several choices; only the first is used, as without streaming."""

import json
from typing import Any

import httpx2
import pytest
from dirty_equals import IsPartialDict

from ag2 import Agent, tool
from ag2.config import OpenAICompletionsConfig

from ._helpers import completion_chunk, completion_sse


def _choice_chunk(index: int, delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
    chunk = completion_chunk(delta, finish_reason)
    chunk["choices"][0]["index"] = index
    return chunk


def _tool_delta(index: int, arguments: str, *, call_id: str | None = None, name: str | None = None) -> dict[str, Any]:
    function: dict[str, Any] = {"arguments": arguments}
    if name is not None:
        function["name"] = name
    call: dict[str, Any] = {"index": 0, "function": function}
    if call_id is not None:
        call["id"] = call_id
        call["type"] = "function"
    return _choice_chunk(index, {"tool_calls": [call]})


def _client(*turns: list[dict[str, Any]], bodies: list[dict[str, Any]]) -> httpx2.AsyncClient:
    remaining = list(turns)

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200, content=completion_sse(remaining.pop(0)), headers={"content-type": "text/event-stream"}
        )

    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


@tool
def get_weather(city: str) -> str:
    return f"Sunny in {city}"


@pytest.mark.asyncio
async def test_streamed_tool_calls_ignore_other_choices() -> None:
    bodies: list[dict[str, Any]] = []
    config = OpenAICompletionsConfig(
        model="test-model",
        api_key="test",
        n=2,
        streaming=True,
        http_client=_client(
            [
                _tool_delta(0, "", call_id="call_a", name="get_weather"),
                _tool_delta(1, "", call_id="call_b", name="get_weather"),
                _tool_delta(0, '{"city": "Paris"}'),
                _tool_delta(1, '{"city": "Rome"}'),
                _choice_chunk(0, {}, "tool_calls"),
                _choice_chunk(1, {}, "tool_calls"),
            ],
            [_choice_chunk(0, {"content": "Sunny."}, "stop"), _choice_chunk(1, {"content": "Rainy."}, "stop")],
            bodies=bodies,
        ),
    )
    agent = Agent("assistant", config=config, tools=[get_weather])

    reply = await agent.ask("Weather in Paris?")

    assert reply.body == "Sunny."
    assert [m for m in bodies[1]["messages"] if m["role"] == "tool"] == [
        IsPartialDict({"tool_call_id": "call_a", "content": "Sunny in Paris"}),
    ]


@pytest.mark.asyncio
async def test_streamed_choice_without_index_is_kept() -> None:
    chunk = _choice_chunk(0, {"content": "Hello"}, "stop")
    del chunk["choices"][0]["index"]
    config = OpenAICompletionsConfig(
        model="test-model",
        api_key="test",
        streaming=True,
        http_client=_client([chunk], bodies=[]),
    )

    reply = await Agent("assistant", config=config).ask("Hi")

    assert reply.body == "Hello"
