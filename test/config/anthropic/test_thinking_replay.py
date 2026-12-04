# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Thinking blocks must survive a tool loop.

With extended thinking on, the API refuses the follow-up request of a tool loop when
the assistant turn carrying the ``tool_use`` does not start with the thinking block
that preceded it: "a final `assistant` message must start with a thinking block".
The block has to come back unmodified, signature included, on both client paths.
"""

import json
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from anthropic.types import Message, ThinkingBlock, ToolUseBlock, Usage
from dirty_equals import IsPartialDict
from fast_depends.use import SerializerCls

from ag2 import Agent, Context, MemoryStream
from ag2.config import AnthropicConfig
from ag2.config.anthropic import AnthropicClient
from ag2.config.anthropic.events import AnthropicThinkingEvent
from ag2.config.anthropic.mappers import convert_messages
from ag2.events import (
    BaseEvent,
    ModelResponse,
    ToolCallEvent,
    ToolCallsEvent,
    ToolResult,
    ToolResultEvent,
    ToolResultsEvent,
)
from test.config.anthropic._helpers import FakeStream

THINKING = ThinkingBlock(type="thinking", thinking="I should call the tool.", signature="sig-abc")
TOOL_USE = ToolUseBlock(type="tool_use", id="toolu_1", name="get_weather", input={"city": "Paris"})


@pytest.mark.asyncio
async def test_non_streaming_records_thinking_block() -> None:
    client = AnthropicClient(api_key="test", prompt_caching=False)
    message = Message.model_construct(
        id="m1",
        type="message",
        role="assistant",
        model="claude-sonnet-5",
        content=[THINKING, TOOL_USE],
        usage=Usage(input_tokens=1, output_tokens=1),
        stop_reason="tool_use",
    )
    stream = MemoryStream()

    await client._process_response(message, Context(stream=stream))

    assert AnthropicThinkingEvent(block=THINKING) in await stream.history.get_events()


@pytest.mark.asyncio
async def test_streaming_accumulates_thinking_and_signature() -> None:
    client = AnthropicClient(api_key="test", prompt_caching=False)
    events = [
        SimpleNamespace(
            type="content_block_start", content_block=ThinkingBlock(type="thinking", thinking="", signature="")
        ),
        SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="thinking_delta", thinking="I should ")),
        SimpleNamespace(
            type="content_block_delta", delta=SimpleNamespace(type="thinking_delta", thinking="call the tool.")
        ),
        SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="signature_delta", signature="sig-abc")),
        SimpleNamespace(type="content_block_stop"),
    ]
    stream = MemoryStream()

    await client._process_stream(FakeStream(events, stop_reason="tool_use"), Context(stream=stream))

    recorded = [e for e in await stream.history.get_events() if isinstance(e, AnthropicThinkingEvent)]
    assert recorded == [AnthropicThinkingEvent(block=THINKING)]


THINKING_PARAM = {"type": "thinking", "thinking": "I should call the tool.", "signature": "sig-abc"}
TOOL_USE_PARAM = {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}


def test_thinking_opens_the_tool_use_turn() -> None:
    history: list[BaseEvent] = [
        AnthropicThinkingEvent(block=THINKING),
        ModelResponse(
            tool_calls=ToolCallsEvent([ToolCallEvent(id="toolu_1", name="get_weather", arguments='{"city": "Paris"}')])
        ),
        ToolResultsEvent(
            results=[ToolResultEvent(parent_id="toolu_1", name="get_weather", result=ToolResult("sunny"))]
        ),
    ]

    turns = convert_messages(history, SerializerCls)

    assert turns == [
        {"role": "assistant", "content": [THINKING_PARAM, TOOL_USE_PARAM]},
        {"role": "user", "content": [IsPartialDict({"type": "tool_result", "tool_use_id": "toolu_1"})]},
    ]


def get_weather(city: str) -> str:
    return "sunny"


class ScriptedMessages:
    """Answers the first request with thinking plus a tool call, the next with text."""

    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.bodies.append(json.loads(request.content))
        if len(self.bodies) == 1:
            content: list[dict[str, Any]] = [THINKING_PARAM, TOOL_USE_PARAM]
            stop = "tool_use"
        else:
            content, stop = [{"type": "text", "text": "Sunny."}], "end_turn"
        return httpx2.Response(
            200,
            json={
                "id": f"msg_{len(self.bodies)}",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5",
                "content": content,
                "stop_reason": stop,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )


@pytest.mark.asyncio
async def test_tool_loop_replays_thinking_block() -> None:
    api = ScriptedMessages()
    config = AnthropicConfig(
        model="claude-sonnet-5",
        api_key="test",
        max_retries=0,
        prompt_caching=False,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(api)),
        extra_body={"thinking": {"type": "enabled", "budget_tokens": 2000}},
    )

    await Agent("a", config=config, tools=[get_weather]).ask("Weather in Paris?")

    assert api.bodies[1]["messages"] == [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": [THINKING_PARAM, TOOL_USE_PARAM]},
        {"role": "user", "content": [IsPartialDict({"type": "tool_result", "tool_use_id": "toolu_1"})]},
    ]
