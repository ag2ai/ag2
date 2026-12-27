# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from dirty_equals import IsPartialDict

from ag2 import Context
from ag2.config import OllamaConfig
from ag2.events import (
    ModelRequest,
    TextInput,
    ToolCallEvent,
    ToolNotFoundEvent,
    ToolResult,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.exceptions import ToolNotFoundError
from test.config.ollama._helpers import FakeOllama, ask, make_call, make_chunk


@pytest.mark.asyncio
class TestToolResultReplay:
    @pytest.mark.parametrize(
        "turn",
        [
            pytest.param([("get_weather", "Paris", "sunny")], id="single"),
            pytest.param([("get_weather", "Paris", "sunny"), ("get_time", "Tokyo", "noon")], id="different-tools"),
            pytest.param([("get_weather", "Paris", "sunny"), ("get_weather", "Tokyo", "rainy")], id="same-tool-twice"),
        ],
    )
    async def test_names_and_order_survive_round_trip(
        self, ollama: FakeOllama, ollama_config: OllamaConfig, context: Context, turn: list[tuple[str, str, str]]
    ) -> None:
        request = ModelRequest([TextInput("go")])
        calls = [make_call(name, city=city) for name, city, _ in turn]
        ollama.chunks = [make_chunk(content="Checking.", tool_calls=calls, done=True)]
        response, _ = await ask(ollama_config, context, messages=[request])
        results = ToolResultsEvent([
            ToolResultEvent.from_call(call, ToolResult(text))
            for call, (_, _, text) in zip(response.tool_calls.calls, turn, strict=True)
        ])
        ollama.chunks = [make_chunk(content="done", done=True)]

        reply, _ = await ask(ollama_config, context, messages=[request, response, results])

        _, replay = ollama.requests
        assert json.loads(replay.content) == IsPartialDict({
            "messages": [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "content": "Checking.",
                    "tool_calls": [{"function": {"name": name, "arguments": {"city": city}}} for name, city, _ in turn],
                },
                *({"role": "tool", "tool_name": name, "content": text} for name, _, text in turn),
            ]
        })
        assert reply.content == "done"

    async def test_unnamed_result_omits_tool_name(
        self, ollama: FakeOllama, ollama_config: OllamaConfig, context: Context
    ) -> None:
        event = ToolResultsEvent([ToolResultEvent(parent_id="call", result=ToolResult("sunny"))])

        await ask(ollama_config, context, messages=[event])

        assert json.loads(ollama.request.content) == IsPartialDict({"messages": [{"role": "tool", "content": "sunny"}]})

    async def test_hallucinated_tool_preserves_name_and_error(
        self, ollama: FakeOllama, ollama_config: OllamaConfig, context: Context
    ) -> None:
        call = ToolCallEvent(name="ghost_tool")
        event = ToolResultsEvent([ToolNotFoundEvent.from_call(call, ToolNotFoundError("ghost_tool"))])

        await ask(ollama_config, context, messages=[event])

        assert json.loads(ollama.request.content) == IsPartialDict({
            "messages": [
                {
                    "role": "tool",
                    "tool_name": "ghost_tool",
                    "content": "ag2.exceptions.ToolNotFoundError: Tool `ghost_tool` not found\n",
                }
            ]
        })
