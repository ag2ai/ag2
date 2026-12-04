# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections import deque
from collections.abc import Sequence
from typing import Literal

import httpx2
import pytest
from anthropic import APIError
from anthropic.types import (
    ContainerUploadBlock,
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
    RedactedThinkingBlock,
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

from ag2 import Agent, Context, MemoryStream
from ag2.compact import TailWindowCompact
from ag2.config.anthropic import AnthropicClient, AnthropicConfig
from ag2.events import (
    BaseEvent,
    BuiltinToolCallEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolResultsEvent,
)
from ag2.knowledge import LOG_PREFIX, EventLogWriter, MemoryKnowledgeStore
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


class ServiceRequest(ModelRequest):
    __conversational__ = False


def _stream_response(message: Message, *, interrupted: bool = False) -> httpx2.Response:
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
        elif isinstance(block, (ToolUseBlock, ServerToolUseBlock)):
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
    if interrupted:
        body = body.split("event: message_delta", 1)[0]
        body += 'event: error\ndata: {"type":"error","error":{"type":"api_error","message":"Interrupted"}}\n\n'
    return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})


class MessagesStub:
    def __init__(self) -> None:
        self.requests: list[dict[str, object]] = []
        self.replies: deque[Message] = deque()
        self.interrupt_first_stream = False

    def reply(
        self,
        content: list[ContentBlock],
        *,
        stop: Literal["tool_use", "end_turn", "pause_turn"] = "end_turn",
        message_id: str | None = None,
    ) -> None:
        self.replies.append(
            Message(
                id=message_id or f"msg_{len(self.requests) + len(self.replies) + 1}",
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
            return _stream_response(message, interrupted=self.interrupt_first_stream and len(self.requests) == 1)
        return httpx2.Response(200, json=message.model_dump(mode="json", exclude_unset=True))


def _config(http_client: httpx2.AsyncClient, *, streaming: bool = False, thinking: bool = True) -> AnthropicConfig:
    return AnthropicConfig(
        model="claude-sonnet-4-6",
        api_key="test",
        max_retries=0,
        prompt_caching=False,
        http_client=http_client,
        streaming=streaming,
        extra_body={"thinking": {"type": "enabled", "budget_tokens": 2000}} if thinking else {},
    )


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
            client = _config(http_client, streaming=streaming).create()
            await _run_weather_tool(client, context, weather, tools)
            reply = await _call(client, context, tools)

        _, follow_up = api.requests
        assert follow_up == IsPartialDict({"messages": _expected_weather_messages(tool_turn)})
        assert reply.content == "Sunny."

    @pytest.mark.parametrize("streaming", [False, True], ids=["json", "sse"])
    @pytest.mark.parametrize("thinking", [False, True], ids=["unsigned", "signed"])
    async def test_replays_text_and_server_tool_blocks_in_response_order(
        self, context: Context, weather: FunctionTool, tool_turn: list[ContentBlock], streaming: bool, thinking: bool
    ) -> None:
        mixed_turn: list[ContentBlock] = [
            tool_turn[0],
            RedactedThinkingBlock(type="redacted_thinking", data="opaque"),
            TextBlock(type="text", text="I'll check the forecast."),
            ServerToolUseBlock(type="server_tool_use", id="srvtoolu_1", name="web_search", input={"query": "Paris"}),
            WebSearchToolResultBlock(type="web_search_tool_result", tool_use_id="srvtoolu_1", content=[]),
            ThinkingBlock(type="thinking", thinking="", signature="sig-after-search"),
            TextBlock(type="text", text="I'll verify locally."),
            tool_turn[1],
        ]
        if not thinking:
            mixed_turn = [block for block in mixed_turn if block.type not in ("thinking", "redacted_thinking")]
        api = MessagesStub()
        api.reply(mixed_turn, stop="tool_use")
        api.reply([TextBlock(type="text", text="Sunny.")])
        tools = [*(await weather.schemas(context)), *(await WebSearchTool().schemas(context))]

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client, streaming=streaming, thinking=thinking).create()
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
            client = _config(http_client).create()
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
            client = _config(http_client).create()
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

    @pytest.mark.parametrize("streaming", [False, True], ids=["json", "sse"])
    async def test_agent_replays_two_tool_rounds_and_next_user_turn(
        self, weather: FunctionTool, tool_turn: list[ContentBlock], streaming: bool
    ) -> None:
        second_turn: list[ContentBlock] = [
            ThinkingBlock(type="thinking", thinking="Check again.", signature="sig-second"),
            ToolUseBlock(type="tool_use", id="toolu_2", name="weather", input={"city": "Lyon"}),
        ]
        final_turn: list[ContentBlock] = [
            RedactedThinkingBlock(type="redacted_thinking", data="opaque"),
            TextBlock(type="text", text="Sunny in both cities."),
        ]
        api = MessagesStub()
        api.reply(tool_turn, stop="tool_use")
        api.reply(second_turn, stop="tool_use")
        api.reply(final_turn)
        api.reply([TextBlock(type="text", text="Tomorrow too.")])
        stream = MemoryStream()

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            agent = Agent("weather", config=_config(http_client, streaming=streaming), tools=[weather])
            await agent.ask("Weather in Paris?", stream=stream)
            await agent.ask("And tomorrow?", stream=stream)

        _, first_follow_up, second_follow_up, next_turn = api.requests
        first_round = _expected_weather_messages(tool_turn)
        both_rounds = [
            *first_round,
            {
                "role": "assistant",
                "content": [block.model_dump(mode="json", exclude_unset=True) for block in second_turn],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_2", "content": "Sunny in Lyon."}],
            },
        ]
        assert first_follow_up == IsPartialDict({"messages": first_round})
        assert second_follow_up == IsPartialDict({"messages": both_rounds})
        assert next_turn == IsPartialDict({
            "messages": [
                *both_rounds,
                {
                    "role": "assistant",
                    "content": [block.model_dump(mode="json", exclude_unset=True) for block in final_turn],
                },
                {"role": "user", "content": "And tomorrow?"},
            ]
        })

    @pytest.mark.parametrize("streaming", [False, True], ids=["json", "sse"])
    @pytest.mark.parametrize("thinking", [False, True], ids=["unsigned", "redacted"])
    async def test_replays_paused_text_and_server_tool_once_on_next_turn(
        self, context: Context, streaming: bool, thinking: bool
    ) -> None:
        paused: list[ContentBlock] = [
            TextBlock(type="text", text="Before search."),
            ServerToolUseBlock(type="server_tool_use", id="srvtoolu_1", name="web_search", input={"query": "Paris"}),
        ]
        if thinking:
            paused.insert(0, RedactedThinkingBlock(type="redacted_thinking", data="opaque"))
        completed: list[ContentBlock] = [
            WebSearchToolResultBlock(type="web_search_tool_result", tool_use_id="srvtoolu_1", content=[]),
            TextBlock(type="text", text="After search."),
        ]
        api = MessagesStub()
        api.reply([*paused, ContainerUploadBlock(type="container_upload", file_id="file_1")], stop="pause_turn")
        api.reply(completed)
        api.reply([TextBlock(type="text", text="Tomorrow too.")])
        tools = await WebSearchTool().schemas(context)
        await context.send(ModelRequest([TextInput("Weather today?")]))

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client, streaming=streaming, thinking=thinking).create()
            await context.send(await _call(client, context, tools))
            await context.send(ModelRequest([TextInput("And tomorrow?")]))
            await _call(client, context, tools)

        _, continuation, next_turn = api.requests
        assert continuation == IsPartialDict({
            "messages": [
                {"role": "user", "content": "Weather today?"},
                {
                    "role": "assistant",
                    "content": [block.model_dump(mode="json", exclude_unset=True) for block in paused],
                },
            ]
        })
        assert next_turn == IsPartialDict({
            "messages": [
                {"role": "user", "content": "Weather today?"},
                {
                    "role": "assistant",
                    "content": [block.model_dump(mode="json", exclude_unset=True) for block in [*paused, *completed]],
                },
                {"role": "user", "content": "And tomorrow?"},
            ]
        })

    @pytest.mark.parametrize("after_snapshot", [False, True], ids=["during-response", "before-response-event"])
    async def test_service_view_does_not_split_replay_group(self, context: Context, after_snapshot: bool) -> None:
        blocks: list[ContentBlock] = [
            RedactedThinkingBlock(type="redacted_thinking", data="opaque"),
            ServerToolUseBlock(type="server_tool_use", id="srvtoolu_1", name="web_search", input={"query": "Paris"}),
            WebSearchToolResultBlock(type="web_search_tool_result", tool_use_id="srvtoolu_1", content=[]),
            TextBlock(type="text", text="Sunny."),
        ]
        api = MessagesStub()
        api.reply(blocks)
        api.reply([TextBlock(type="text", text="Tomorrow too.")])
        tools = await WebSearchTool().schemas(context)
        await context.send(ModelRequest([TextInput("Weather today?")]))
        status = ServiceRequest([TextInput("Status update")], origin="service")

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client).create()
            response = await _call(client, context, tools)
            history = list(await context.stream.history.get_events())
            insert_at = (
                len(history)
                if after_snapshot
                else next(i + 1 for i, event in enumerate(history) if isinstance(event, BuiltinToolCallEvent))
            )
            history.insert(insert_at, status)
            history.extend([response, ModelRequest([TextInput("And tomorrow?")])])
            await _call(client, context, tools, history=history)

        _, next_turn = api.requests
        assert next_turn == IsPartialDict({
            "messages": [
                {"role": "user", "content": "Weather today?"},
                {"role": "user", "content": "Status update"},
                {
                    "role": "assistant",
                    "content": [block.model_dump(mode="json", exclude_unset=True) for block in blocks],
                },
                {"role": "user", "content": "And tomorrow?"},
            ]
        })

    async def test_replay_pairs_each_response_even_with_repeated_provider_ids(self, context: Context) -> None:
        api = MessagesStub()
        first = ThinkingBlock(type="thinking", thinking="First", signature="sig-first")
        second = ThinkingBlock(type="thinking", thinking="Second", signature="sig-second")
        api.reply([first], message_id="msg_repeated")
        api.reply([second], message_id="msg_repeated")
        api.reply([TextBlock(type="text", text="Done.")])

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client).create()
            for question in ("First question", "Second question"):
                await context.send(ModelRequest([TextInput(question)]))
                await context.send(await _call(client, context, []))
            await context.send(ModelRequest([TextInput("Follow-up")]))
            await _call(client, context, [])

        assert api.requests[-1] == IsPartialDict({
            "messages": [
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": [first.model_dump(mode="json")]},
                {"role": "user", "content": "Second question"},
                {"role": "assistant", "content": [second.model_dump(mode="json")]},
                {"role": "user", "content": "Follow-up"},
            ]
        })

    async def test_interrupted_stream_does_not_replay_observed_server_call(self, context: Context) -> None:
        api = MessagesStub()
        api.interrupt_first_stream = True
        api.reply([
            ServerToolUseBlock(type="server_tool_use", id="srvtoolu_1", name="web_search", input={"query": "A"})
        ])
        api.reply([TextBlock(type="text", text="Done.")])
        tools = await WebSearchTool().schemas(context)
        await context.send(ModelRequest([TextInput("First question")]))

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client, streaming=True, thinking=False).create()
            with pytest.raises(APIError, match="Interrupted"):
                await _call(client, context, tools)
            history = list(await context.stream.history.get_events())
            assert any(isinstance(event, BuiltinToolCallEvent) for event in history)
            await context.send(ModelRequest([TextInput("Follow-up")]))
            await _call(client, context, tools)

        assert api.requests[-1] == IsPartialDict({
            "messages": [
                {"role": "user", "content": "First question"},
                {"role": "user", "content": "Follow-up"},
            ]
        })

    async def test_unmatched_snapshot_does_not_replace_later_response(self, context: Context) -> None:
        api = MessagesStub()
        api.reply([
            RedactedThinkingBlock(type="redacted_thinking", data="opaque"),
            ServerToolUseBlock(type="server_tool_use", id="srvtoolu_a", name="web_search", input={"query": "A"}),
            WebSearchToolResultBlock(type="web_search_tool_result", tool_use_id="srvtoolu_a", content=[]),
            TextBlock(type="text", text="A"),
        ])
        api.reply([TextBlock(type="text", text="Done.")])
        await context.send(ModelRequest([TextInput("Question")]))
        tools = await WebSearchTool().schemas(context)

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client).create()
            # The earlier request published its snapshot, but its response was not retained.
            await _call(client, context, tools)
            await context.send(ModelResponse(message=ModelMessage("B"), response_id="msg_b", provider="anthropic"))
            await context.send(ModelRequest([TextInput("Follow-up")]))
            await _call(client, context, tools)

        _, next_turn = api.requests
        assert next_turn == IsPartialDict({
            "messages": [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": [{"type": "text", "text": "B"}]},
                {"role": "user", "content": "Follow-up"},
            ]
        })

    @pytest.mark.parametrize("status", [False, True], ids=["ordinary", "with-status"])
    async def test_restores_legacy_thinking_record(
        self, context: Context, weather: FunctionTool, tool_turn: list[ContentBlock], status: bool
    ) -> None:
        api = MessagesStub()
        api.reply([tool_turn[1]], stop="tool_use")
        api.reply([TextBlock(type="text", text="Done.")])
        tools = await weather.schemas(context)
        store = MemoryKnowledgeStore()
        await store.write(
            f"{LOG_PREFIX}{context.stream.id}.jsonl",
            json.dumps({
                "type": "ag2.config.anthropic.events.AnthropicThinkingEvent",
                "data": {
                    "block": {
                        "__pydantic__": "anthropic.types.thinking_block.ThinkingBlock",
                        "data": tool_turn[0].model_dump(mode="json"),
                    },
                },
            }),
        )
        [legacy] = await EventLogWriter(store).load(context.stream.id)
        await context.send(ModelRequest([TextInput("Weather in Paris?")]))

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client).create()
            response = await _call(client, context, tools)
            await context.send(legacy)
            history = list(await context.stream.history.get_events())
            if status:
                history.append(ServiceRequest([TextInput("Status update")], origin="service"))
            await context.send(response)
            [call] = response.tool_calls.calls
            results = ToolResultsEvent(results=[await weather(call, context)])
            await _call(client, context, tools, history=[*history, response, results])

        _, follow_up = api.requests
        expected = _expected_weather_messages(tool_turn)
        if status:
            expected.insert(1, {"role": "user", "content": "Status update"})
        assert follow_up == IsPartialDict({"messages": expected})

    async def test_compaction_keeps_signed_tool_round_within_budget(
        self, context: Context, weather: FunctionTool, tool_turn: list[ContentBlock]
    ) -> None:
        api = MessagesStub()
        api.reply(tool_turn, stop="tool_use")
        api.reply([TextBlock(type="text", text="Done.")])
        tools = await weather.schemas(context)
        await context.send(ModelRequest([TextInput("Discard this old turn")]))
        await context.send(ModelResponse(message=ModelMessage("Old answer")))

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client).create()
            await _run_weather_tool(client, context, weather, tools)
            compacted = await TailWindowCompact(target=3).compact(
                list(await context.stream.history.get_events()), context, store=None
            )
            await _call(client, context, tools, history=compacted)

        _, follow_up = api.requests
        assert follow_up == IsPartialDict({"messages": _expected_weather_messages(tool_turn)})
