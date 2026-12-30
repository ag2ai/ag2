# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from dirty_equals import IsPartialDict, IsStr
from ollama import Message

from ag2 import Agent, Context
from ag2.config import OllamaConfig
from ag2.events import ModelMessage, ModelMessageChunk, ToolResult, ToolResultEvent, ToolResultsEvent, Usage
from ag2.exceptions import HumanInputNotProvidedError
from ag2.history import HUMAN_INPUT_ABANDONED_TOOL_RESULT
from ag2.testing import TestConfig, TrackingConfig
from test.config.ollama._helpers import FakeOllama, ask, make_call, make_chunk


def _calls(first: int, count: int) -> list[Message.ToolCall]:
    return [make_call(f"tool_{n}", value=n) for n in range(first, first + count)]


def _expected(count: int) -> list[dict[str, object]]:
    return [
        {
            "id": IsStr(min_length=1),
            "type": "function",
            "function": {"name": f"tool_{n}", "arguments": f'{{"value": {n}}}'},
        }
        for n in range(count)
    ]


def finish() -> str:
    return "done"


async def ask_human(ctx: Context) -> str:
    return await ctx.input("Confirm?")


@pytest.mark.asyncio
class TestToolCallIds:
    @pytest.mark.parametrize(
        ("streaming", "chunk_sizes"),
        [
            (True, (2, 1, 0)),
            (True, (2, 2, 0)),
            (True, (4, 2, 0)),
            (True, (3, 1, 0)),
            (True, (1, 2, 0)),
            (True, (1, 1, 0)),
            (True, (2, 0)),
            (True, (0, 2, 0, 1, 0)),
            (True, (1, 0, 0, 3, 0)),
            pytest.param(True, (2, 1), id="calls-in-final-chunk"),
            pytest.param(False, (3,), id="non-streaming"),
        ],
    )
    async def test_unique_and_ordered_across_chunks(
        self,
        ollama: FakeOllama,
        ollama_config: OllamaConfig,
        context: Context,
        streaming: bool,
        chunk_sizes: tuple[int, ...],
    ) -> None:
        ollama.chunks = []
        count = 0
        for index, size in enumerate(chunk_sizes):
            ollama.chunks.append(make_chunk(tool_calls=_calls(count, size), done=index == len(chunk_sizes) - 1))
            count += size

        result, events = await ask(ollama_config.copy(streaming=streaming), context)

        assert json.loads(ollama.request.content) == IsPartialDict({"stream": streaming})
        assert result.to_api() == {"role": "assistant", "content": None, "tool_calls": _expected(count)}
        assert len({call.id for call in result.tool_calls.calls}) == count
        assert result.usage == Usage(prompt_tokens=4, completion_tokens=6, total_tokens=10)
        assert (result.model, result.provider, result.finish_reason) == ("resolved-model", "ollama", "stop")
        assert events == []

    async def test_unique_alongside_streamed_text(
        self, ollama: FakeOllama, ollama_config: OllamaConfig, context: Context
    ) -> None:
        ollama.chunks = [
            make_chunk(content="Running ", tool_calls=_calls(0, 2)),
            make_chunk(content="tools", tool_calls=_calls(2, 1)),
            make_chunk(done=True),
        ]

        result, events = await ask(ollama_config.copy(streaming=True), context)

        assert result.to_api() == {"role": "assistant", "content": "Running tools", "tool_calls": _expected(3)}
        assert len({call.id for call in result.tool_calls.calls}) == 3
        assert events == [ModelMessageChunk("Running "), ModelMessageChunk("tools"), ModelMessage("Running tools")]

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_unique_across_responses(
        self, ollama: FakeOllama, ollama_config: OllamaConfig, context: Context, streaming: bool
    ) -> None:
        ollama.chunks = [make_chunk(tool_calls=_calls(0, 2), done=True)]
        config = ollama_config.copy(streaming=streaming)

        first, _ = await ask(config, context)
        second, _ = await ask(config, context)

        for response in (first, second):
            assert response.to_api() == {"role": "assistant", "content": None, "tool_calls": _expected(2)}
        calls = [*first.tool_calls.calls, *second.tool_calls.calls]
        assert len({call.id for call in calls}) == 4

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_later_unanswered_tool_call_is_not_hidden_by_an_earlier_result(
        self, ollama: FakeOllama, ollama_config: OllamaConfig, context: Context, streaming: bool
    ) -> None:
        config = ollama_config.copy(streaming=streaming)
        ollama.chunks = [make_chunk(tool_calls=[make_call("finish")], done=True)]
        first, _ = await ask(config, context)
        ollama.chunks = [make_chunk(tool_calls=[make_call("ask_human")], done=True)]
        second, _ = await ask(config, context)
        [finished] = first.tool_calls.calls
        [unanswered] = second.tool_calls.calls
        tracking = TrackingConfig(TestConfig(first, "completed"))
        agent = Agent("assistant", config=tracking, tools=[finish, ask_human])

        reply = await agent.ask("First turn", stream=context.stream)
        with pytest.raises(HumanInputNotProvidedError):
            await agent.ask("Second turn", stream=context.stream, config=TestConfig(second, raise_tool_errors=False))

        assert reply.body == "completed"
        successful = ToolResultEvent(parent_id=finished.id, name="finish", result=ToolResult("done"))
        _, follow_up = tracking.calls
        assert [e for e in follow_up.messages if isinstance(e, ToolResultsEvent)] == [ToolResultsEvent([successful])]
        results = [
            result
            for event in await context.stream.history.get_events()
            if isinstance(event, ToolResultsEvent)
            for result in event.results
        ]
        assert results == [
            successful,
            ToolResultEvent(
                parent_id=unanswered.id, name="ask_human", result=ToolResult(HUMAN_INPUT_ABANDONED_TOOL_RESULT)
            ),
        ]
