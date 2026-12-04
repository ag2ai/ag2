# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections import deque
from collections.abc import Sequence
from typing import Literal

import httpx2
import pytest
from anthropic.types import (
    ContentBlock,
    InputJSONDelta,
    Message,
    MessageDeltaUsage,
    RawContentBlockDelta,
    RawContentBlockDeltaEvent,
    RawContentBlockStartEvent,
    RawContentBlockStopEvent,
    RawMessageDeltaEvent,
    RawMessageStartEvent,
    RawMessageStopEvent,
    RawMessageStreamEvent,
    ServerToolUseBlock,
    SignatureDelta,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ThinkingDelta,
    ToolUseBlock,
    Usage,
    WebSearchToolResultBlock,
)
from anthropic.types.raw_message_delta_event import Delta
from dirty_equals import IsPartialDict
from fast_depends.use import SerializerCls

from ag2 import Context
from ag2.config.anthropic import AnthropicClient, AnthropicConfig
from ag2.events import BaseEvent, ModelRequest, ModelResponse, TextInput, ToolResultsEvent
from ag2.policies import SlidingWindowPolicy
from ag2.tools import WebSearchTool, tool
from ag2.tools.final.function_tool import FunctionTool
from ag2.tools.schemas import ToolSchema


def _weather(city: str) -> str:
    return f"Sunny in {city}."


@pytest.fixture
def weather() -> FunctionTool:
    return tool(_weather, name="weather")


@pytest.fixture
def tool_turn() -> list[ContentBlock]:
    return [
        ThinkingBlock(type="thinking", thinking="Check the forecast.", signature="sig-tool"),
        ToolUseBlock(type="tool_use", id="toolu_1", name="weather", input={"city": "Paris"}),
    ]


def _stream_response(message: Message) -> httpx2.Response:
    events: list[RawMessageStreamEvent] = [
        RawMessageStartEvent(
            type="message_start", message=message.model_copy(update={"content": [], "stop_reason": None})
        )
    ]
    for index, block in enumerate(message.content):
        start = block
        deltas: list[RawContentBlockDelta] = []
        if isinstance(block, ThinkingBlock):
            start = ThinkingBlock(type="thinking", thinking="", signature="")
            deltas = [
                ThinkingDelta(type="thinking_delta", thinking=block.thinking[:5]),
                ThinkingDelta(type="thinking_delta", thinking=block.thinking[5:]),
                SignatureDelta(type="signature_delta", signature=block.signature),
            ]
        elif isinstance(block, ToolUseBlock):
            start = block.model_copy(update={"input": {}})
            deltas = [InputJSONDelta(type="input_json_delta", partial_json=json.dumps(block.input))]
        elif isinstance(block, TextBlock):
            start = TextBlock(type="text", text="")
            deltas = [TextDelta(type="text_delta", text=block.text)]
        events.append(RawContentBlockStartEvent(type="content_block_start", index=index, content_block=start))
        events.extend(
            RawContentBlockDeltaEvent(type="content_block_delta", index=index, delta=delta) for delta in deltas
        )
        events.append(RawContentBlockStopEvent(type="content_block_stop", index=index))
    events.extend([
        RawMessageDeltaEvent(
            type="message_delta",
            delta=Delta(stop_reason=message.stop_reason, stop_sequence=None),
            usage=MessageDeltaUsage(output_tokens=message.usage.output_tokens),
        ),
        RawMessageStopEvent(type="message_stop"),
    ])
    body = "".join(f"event: {event.type}\ndata: {event.model_dump_json(exclude_unset=True)}\n\n" for event in events)
    return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})


class MessagesStub:
    def __init__(self) -> None:
        self.requests: list[dict[str, object]] = []
        self.replies: deque[Message] = deque()

    def reply(self, content: list[ContentBlock], *, stop: Literal["tool_use", "end_turn"] = "end_turn") -> None:
        self.replies.append(
            Message(
                id=f"msg_{len(self.requests) + len(self.replies) + 1}",
                type="message",
                role="assistant",
                model="claude-sonnet-4-6",
                content=content,
                stop_reason=stop,
                usage=Usage(input_tokens=4000, output_tokens=1),
            )
        )

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body: dict[str, object] = json.loads(request.content)
        self.requests.append(body)
        message = self.replies.popleft()
        if body.get("stream") is True:
            return _stream_response(message)
        return httpx2.Response(200, json=message.model_dump(mode="json", exclude_unset=True))


def _client(http_client: httpx2.AsyncClient, *, streaming: bool = False) -> AnthropicClient:
    return AnthropicConfig(
        model="claude-sonnet-4-6",
        api_key="test",
        max_retries=0,
        prompt_caching=False,
        http_client=http_client,
        streaming=streaming,
        extra_body={"thinking": {"type": "enabled", "budget_tokens": 2000}},
    ).create()


async def _call(
    client: AnthropicClient,
    context: Context,
    tools: Sequence[ToolSchema],
    *,
    history: Sequence[BaseEvent] | None = None,
) -> ModelResponse:
    assert SerializerCls is not None
    if history is None:
        history = list(await context.stream.history.get_events())
    return await client(messages=history, context=context, response_schema=None, serializer=SerializerCls, tools=tools)


async def _run_weather_tool(
    client: AnthropicClient, context: Context, weather: FunctionTool, tools: Sequence[ToolSchema]
) -> None:
    await context.send(ModelRequest([TextInput("Weather in Paris?")]))
    response = await _call(client, context, tools)
    await context.send(response)
    [call] = response.tool_calls.calls
    await context.send(ToolResultsEvent(results=[await weather(call, context)]))


def _expected_weather_messages(turn: list[ContentBlock]) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": [block.model_dump(mode="json", exclude_unset=True) for block in turn]},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "Sunny in Paris."}],
        },
    ]


@pytest.mark.asyncio
class TestAnthropicThinkingReplay:
    @pytest.mark.parametrize("streaming", [False, True], ids=["json", "sse"])
    async def test_returns_signed_thinking_with_tool_result(
        self, context: Context, weather: FunctionTool, tool_turn: list[ContentBlock], streaming: bool
    ) -> None:
        api = MessagesStub()
        api.reply(tool_turn, stop="tool_use")
        api.reply([TextBlock(type="text", text="Sunny.")])
        tools = await weather.schemas(context)

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _client(http_client, streaming=streaming)
            await _run_weather_tool(client, context, weather, tools)
            reply = await _call(client, context, tools)

        _, follow_up = api.requests
        assert follow_up == IsPartialDict({"messages": _expected_weather_messages(tool_turn)})
        assert reply.content == "Sunny."

    async def test_replays_text_and_server_tool_blocks_in_response_order(
        self, context: Context, weather: FunctionTool, tool_turn: list[ContentBlock]
    ) -> None:
        mixed_turn: list[ContentBlock] = [
            tool_turn[0],
            TextBlock(type="text", text="I'll check the forecast."),
            ServerToolUseBlock(type="server_tool_use", id="srvtoolu_1", name="web_search", input={"query": "Paris"}),
            WebSearchToolResultBlock(type="web_search_tool_result", tool_use_id="srvtoolu_1", content=[]),
            ThinkingBlock(type="thinking", thinking="", signature="sig-after-search"),
            tool_turn[1],
        ]
        api = MessagesStub()
        api.reply(mixed_turn, stop="tool_use")
        api.reply([TextBlock(type="text", text="Sunny.")])
        tools = [*(await weather.schemas(context)), *(await WebSearchTool().schemas(context))]

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _client(http_client)
            await _run_weather_tool(client, context, weather, tools)
            await _call(client, context, tools)

        _, follow_up = api.requests
        assert follow_up == IsPartialDict({"messages": _expected_weather_messages(mixed_turn)})

    async def test_trimming_signed_turn_drops_dependent_tool_round(
        self, context: Context, weather: FunctionTool, tool_turn: list[ContentBlock]
    ) -> None:
        api = MessagesStub()
        api.reply(tool_turn, stop="tool_use")
        api.reply([TextBlock(type="text", text="A new answer.")])
        tools = await weather.schemas(context)
        policy = SlidingWindowPolicy(max_events=3)

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _client(http_client)
            await _run_weather_tool(client, context, weather, tools)
            await context.send(ModelRequest([TextInput("New question")]))
            _, trimmed = await policy.apply([], list(await context.stream.history.get_events()), context)
            await _call(client, context, tools, history=trimmed)

        _, follow_up = api.requests
        assert follow_up == IsPartialDict({"messages": [{"role": "user", "content": "New question"}]})

    async def test_replays_completed_answer_on_next_user_turn(self, context: Context) -> None:
        final_turn: list[ContentBlock] = [
            ThinkingBlock(type="thinking", thinking="", signature="sig-final"),
            TextBlock(type="text", text="Sunny."),
        ]
        api = MessagesStub()
        api.reply(final_turn)
        api.reply([TextBlock(type="text", text="Tomorrow too.")])
        await context.send(ModelRequest([TextInput("Weather today?")]))

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _client(http_client)
            response = await _call(client, context, [])
            await context.send(response)
            await context.send(ModelRequest([TextInput("And tomorrow?")]))
            await _call(client, context, [])

        _, follow_up = api.requests
        assert follow_up == IsPartialDict({
            "messages": [
                {"role": "user", "content": "Weather today?"},
                {
                    "role": "assistant",
                    "content": [block.model_dump(mode="json", exclude_unset=True) for block in final_turn],
                },
                {"role": "user", "content": "And tomorrow?"},
            ]
        })
