# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Anthropic splits one answer across several ``TextBlock``s whenever citations
or interleaved server tools are used. All non-empty text blocks must be retained
in ``ModelResponse.message`` (as ``MultipartModelMessage`` when more than one
block is present) and emitted once as a completed ``ModelMessage`` on the stream,
both for non-streaming and streaming turns.
"""

from collections.abc import Iterable
from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest
from anthropic.types import Message, ServerToolUseBlock, TextBlock, ToolUseBlock, Usage

from ag2 import Agent, Context, MemoryStream
from ag2.config.anthropic import AnthropicClient
from ag2.events import (
    BaseEvent,
    ModelMessage,
    ModelMessageChunk,
    ModelResponse,
    MultipartModelMessage,
)
from ag2.testing import TestConfig
from test.config.anthropic._helpers import FakeStream


async def _append_event(captured: list[BaseEvent], event: BaseEvent) -> None:
    captured.append(event)


def _record_events(stream: MemoryStream) -> list[BaseEvent]:
    captured: list[BaseEvent] = []
    stream.subscribe(partial(_append_event, captured))
    return captured


async def _process(content: Iterable[Any]) -> tuple[ModelResponse, list[BaseEvent]]:
    client = AnthropicClient(api_key="test", prompt_caching=False)
    stream = MemoryStream()
    captured = _record_events(stream)
    message = Message.model_construct(
        id="m1",
        type="message",
        role="assistant",
        model="claude-sonnet-5",
        content=list(content),
        usage=Usage(input_tokens=10, output_tokens=20),
        stop_reason="end_turn",
    )
    response = await client._process_response(message, Context(stream=stream))
    return response, captured


async def _process_stream(events: list[Any]) -> tuple[ModelResponse, list[BaseEvent]]:
    client = AnthropicClient(api_key="test", prompt_caching=False)
    stream = MemoryStream()
    captured = _record_events(stream)
    response = await client._process_stream(FakeStream(events), Context(stream=stream))
    return response, captured


def _text_start(text: str = "") -> Any:
    return SimpleNamespace(type="content_block_start", content_block=SimpleNamespace(type="text", text=text))


def _text_delta(text: str) -> Any:
    return SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="text_delta", text=text))


def _stop() -> Any:
    return SimpleNamespace(type="content_block_stop")


@pytest.mark.asyncio
async def test_single_text_block() -> None:
    response, events = await _process([TextBlock(text="Reykjavík.", type="text")])

    assert response.message == ModelMessage("Reykjavík.")
    assert response.content == "Reykjavík."
    assert [e for e in events if isinstance(e, ModelMessage)] == [ModelMessage("Reykjavík.")]


@pytest.mark.asyncio
async def test_no_text_the_provider_sent_is_lost() -> None:
    blocks = [
        TextBlock(text="The capital of Iceland is Reykjavík.", type="text"),
        TextBlock(text=" ", type="text"),
        TextBlock(text="It sits on Faxa Bay.", type="text"),
    ]

    response, events = await _process(blocks)

    expected = "The capital of Iceland is Reykjavík. It sits on Faxa Bay."
    assert response.message == MultipartModelMessage([
        "The capital of Iceland is Reykjavík.",
        " ",
        "It sits on Faxa Bay.",
    ])
    assert response.content == expected
    assert [e for e in events if isinstance(e, ModelMessage)] == [ModelMessage(expected)]

    reply = await Agent("anthropic", config=TestConfig(response)).ask("hello")
    assert reply.body == expected


@pytest.mark.asyncio
async def test_trailing_and_interleaved_empty_text_blocks_are_skipped() -> None:
    single, single_events = await _process([
        TextBlock(text="Keep me.", type="text"),
        TextBlock(text="", type="text"),
    ])
    assert single.message == ModelMessage("Keep me.")
    assert [e for e in single_events if isinstance(e, ModelMessage)] == [ModelMessage("Keep me.")]

    multi, multi_events = await _process([
        TextBlock(text="", type="text"),
        TextBlock(text="Part 1.", type="text"),
        TextBlock(text="", type="text"),
        TextBlock(text=" Part 2.", type="text"),
        TextBlock(text="", type="text"),
    ])
    assert multi.message == MultipartModelMessage(["Part 1.", " Part 2."])
    assert multi.content == "Part 1. Part 2."
    assert [e for e in multi_events if isinstance(e, ModelMessage)] == [ModelMessage("Part 1. Part 2.")]

    empty, empty_events = await _process([TextBlock(text="", type="text")])
    assert empty.message is None
    assert empty.content is None
    assert [e for e in empty_events if isinstance(e, ModelMessage)] == []


@pytest.mark.asyncio
async def test_text_blocks_interleaved_with_tool_use_are_preserved() -> None:
    response, events = await _process([
        TextBlock(text="Checking weather...", type="text"),
        ServerToolUseBlock(id="srv_1", name="web_search", input={"query": "iceland"}, type="server_tool_use"),
        TextBlock(text=" Calling local tool.", type="text"),
        ToolUseBlock(id="tc_1", name="get_weather", input={"city": "Reykjavik"}, type="tool_use"),
    ])

    assert response.message == MultipartModelMessage(["Checking weather...", " Calling local tool."])
    assert response.content == "Checking weather... Calling local tool."
    assert [c.id for c in response.tool_calls.calls] == ["tc_1"]
    assert [e for e in events if isinstance(e, ModelMessage)] == [
        ModelMessage("Checking weather... Calling local tool.")
    ]


@pytest.mark.asyncio
async def test_streaming_preserves_multiple_text_blocks() -> None:
    response, events = await _process_stream([
        _text_start(),
        _text_delta("The capital of Iceland is "),
        _text_delta("Reykjavík."),
        _stop(),
        _text_start(),
        _text_delta(""),
        _stop(),
        _text_start(),
        _text_delta(" It sits on Faxa Bay."),
        _stop(),
    ])

    assert response.message == MultipartModelMessage(["The capital of Iceland is Reykjavík.", " It sits on Faxa Bay."])
    assert response.content == "The capital of Iceland is Reykjavík. It sits on Faxa Bay."
    assert [e for e in events if isinstance(e, ModelMessageChunk)] == [
        ModelMessageChunk("The capital of Iceland is "),
        ModelMessageChunk("Reykjavík."),
        ModelMessageChunk(""),
        ModelMessageChunk(" It sits on Faxa Bay."),
    ]
    assert [e for e in events if isinstance(e, ModelMessage)] == [
        ModelMessage("The capital of Iceland is Reykjavík. It sits on Faxa Bay.")
    ]


@pytest.mark.asyncio
async def test_streaming_single_text_block_produces_model_message() -> None:
    response, events = await _process_stream([
        _text_start(),
        _text_delta("Hello "),
        _text_delta("world."),
        _stop(),
    ])

    assert response.message == ModelMessage("Hello world.")
    assert [e for e in events if isinstance(e, ModelMessage)] == [ModelMessage("Hello world.")]


@pytest.mark.asyncio
async def test_streaming_retains_unclosed_text_block_on_early_eof() -> None:
    response, events = await _process_stream([
        _text_start(),
        _text_delta("First block."),
        _stop(),
        _text_start(),
        _text_delta(" Truncated second"),
    ])

    assert response.message == MultipartModelMessage(["First block.", " Truncated second"])
    assert response.content == "First block. Truncated second"
    assert [e for e in events if isinstance(e, ModelMessage)] == [ModelMessage("First block. Truncated second")]


@pytest.mark.asyncio
async def test_streaming_accepts_text_delta_without_block_start() -> None:
    response, events = await _process_stream([
        _text_delta("Loose delta."),
    ])

    assert response.message == ModelMessage("Loose delta.")
    assert [e for e in events if isinstance(e, ModelMessage)] == [ModelMessage("Loose delta.")]
