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
    CitationCharLocation,
    ContainerUploadBlock,
    ContentBlock,
    Message,
    RedactedThinkingBlock,
    ServerToolCaller,
    ServerToolUseBlock,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
    Usage,
    WebSearchToolResultBlock,
)
from dirty_equals import IsPartialDict
from fast_depends.pydantic import PydanticSerializer
from pydantic import TypeAdapter
from typing_extensions import TypedDict

from ag2 import Context
from ag2.compact import TailWindowCompact
from ag2.config.anthropic import AnthropicClient, AnthropicConfig
from ag2.config.anthropic.events import (
    AnthropicAssistantEvent,
    AnthropicContainerUploadEvent,
    AnthropicModelResponse,
    AnthropicRedactedThinkingObservation,
    AnthropicServerToolCallObservation,
    AnthropicServerToolResultObservation,
    AnthropicThinkingEvent,
)
from ag2.events import (
    BaseEvent,
    BuiltinToolCallEvent,
    DrainedModelRequest,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    MultipartModelMessage,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolResult,
    ToolResultEvent,
    ToolResultsEvent,
    UnknownEvent,
)
from ag2.knowledge import LOG_PREFIX, EventLogWriter, MemoryKnowledgeStore
from ag2.policies import SlidingWindowPolicy
from ag2.tools import WebSearchTool, tool
from ag2.tools.final.function_tool import FunctionTool
from ag2.tools.schemas import ToolSchema
from test.config.anthropic._helpers import stream_response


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


def _decode_text_parts(parts: list[dict[str, object]]) -> list[TextInput]:
    assert all(part["__event__"] == "ag2.events.input_events.TextInput" for part in parts)
    return [TextInput.from_dict(part) for part in parts]


class _SavedResult(TypedDict):
    parts: list[dict[str, object]]
    final: bool
    metadata: dict[str, object]


def _decode_tool_result(record: dict[str, object]) -> ToolResult:
    data = TypeAdapter(_SavedResult).validate_python(record["data"])
    return ToolResult(parts=_decode_text_parts(data["parts"]), final=data["final"], metadata=data["metadata"])


def _decode_tool_results(results: list[dict[str, object]]) -> list[ToolResultEvent]:
    assert all(result["__event__"] == "ag2.events.tool_events.ToolResultEvent" for result in results)
    return [ToolResultEvent.from_dict(result, field_decoders={"result": _decode_tool_result}) for result in results]


def _decode_content_blocks(blocks: list[dict[str, object]]) -> list[ContentBlock]:
    return TypeAdapter(list[ContentBlock]).validate_python([block["data"] for block in blocks])


def _decode_replay_record(raw: UnknownEvent) -> BaseEvent:
    # These trajectories replay text, tool results, and Anthropic-native observations.
    # Choose the concrete schema in test code; the archive itself stays raw.
    match raw.type_name:
        case "ag2.events.input_events.ModelRequest":
            return ModelRequest.from_dict(raw.data, field_decoders={"parts": _decode_text_parts})
        case "ag2.events.input_events.DrainedModelRequest":
            return DrainedModelRequest.from_dict(raw.data, field_decoders={"parts": _decode_text_parts})
        case "ag2.events.types.ModelResponse":
            return ModelResponse.from_dict(raw.data)
        case "ag2.events.tool_events.ToolResultEvent":
            return ToolResultEvent.from_dict(raw.data, field_decoders={"result": _decode_tool_result})
        case "ag2.events.tool_events.ToolResultsEvent":
            return ToolResultsEvent.from_dict(raw.data, field_decoders={"results": _decode_tool_results})
        case "ag2.config.anthropic.events.AnthropicModelResponse":
            return AnthropicModelResponse.from_dict(raw.data, field_decoders={"replay_blocks": _decode_content_blocks})
        case "ag2.config.anthropic.events.AnthropicAssistantEvent":
            return AnthropicAssistantEvent.from_dict(raw.data, field_decoders={"blocks": _decode_content_blocks})
        case "ag2.config.anthropic.events.AnthropicContainerUploadEvent":
            return AnthropicContainerUploadEvent.from_dict(raw.data)
        case "ag2.config.anthropic.events.AnthropicRedactedThinkingObservation":
            return AnthropicRedactedThinkingObservation.from_dict(raw.data)
        case "ag2.config.anthropic.events.AnthropicServerToolCallObservation":
            return AnthropicServerToolCallObservation.from_dict(raw.data)
        case "ag2.config.anthropic.events.AnthropicServerToolResultObservation":
            return AnthropicServerToolResultObservation.from_dict(
                raw.data, field_decoders={"result": _decode_tool_result}
            )
        case _:
            return raw


async def _load_replay_history(log: EventLogWriter, context: Context) -> list[BaseEvent]:
    return [_decode_replay_record(raw) for raw in await log.load(context.stream.id)]


async def _load_legacy_split_snapshot(context: Context) -> AnthropicAssistantEvent:
    store = MemoryKnowledgeStore()
    await store.write(
        f"{LOG_PREFIX}{context.stream.id}.jsonl",
        '{"type":"ag2.config.anthropic.events.AnthropicAssistantEvent","data":'
        '{"response_id":"msg_repeated","blocks":[{"__pydantic__":"anthropic.types.thinking_block.ThinkingBlock",'
        '"data":{"type":"thinking","thinking":"A","signature":"sig-A"}}]}}',
    )
    [raw] = await EventLogWriter(store).load(context.stream.id)
    assert raw.type_name == "ag2.config.anthropic.events.AnthropicAssistantEvent"
    return AnthropicAssistantEvent.from_dict(raw.data, field_decoders={"blocks": _decode_content_blocks})


class MessagesStub:
    def __init__(self) -> None:
        self.requests: list[dict[str, object]] = []
        self.replies: deque[Message] = deque()
        self.first_stream_interruption: Literal["error", "eof"] | None = None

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
            interruption = self.first_stream_interruption if len(self.requests) == 1 else None
            return stream_response(message, interruption=interruption)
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
    if history is None:
        history = list(await context.stream.history.get_events())
    return await client(
        messages=history, context=context, response_schema=None, serializer=PydanticSerializer(), tools=tools
    )


async def _run_weather_tool(
    client: AnthropicClient, context: Context, weather: FunctionTool, tools: Sequence[ToolSchema]
) -> None:
    await context.send(ModelRequest([TextInput("Weather in Paris?")]))
    await _finish_weather_tool(await _call(client, context, tools), context, weather)


async def _finish_weather_tool(response: ModelResponse, context: Context, weather: FunctionTool) -> None:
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
    @pytest.mark.parametrize("with_status", [False, True], ids=["without-status", "with-status"])
    async def test_returns_signed_thinking_with_tool_result(
        self, context: Context, weather: FunctionTool, tool_turn: list[ContentBlock], streaming: bool, with_status: bool
    ) -> None:
        api = MessagesStub()
        api.reply(tool_turn, stop="tool_use")
        api.reply([TextBlock(type="text", text="Sunny.")])
        tools = await weather.schemas(context)

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client, streaming=streaming).create()
            await _run_weather_tool(client, context, weather, tools)
            history = list(await context.stream.history.get_events())
            if with_status:
                before_results = next(i for i, event in enumerate(history) if isinstance(event, ToolResultsEvent))
                history.insert(before_results, ServiceRequest([TextInput("Status update")], origin="service"))
            reply = await _call(client, context, tools, history=history)

        _, follow_up = api.requests
        expected = _expected_weather_messages(tool_turn)
        if with_status:
            expected.append({"role": "user", "content": "Status update"})
        assert follow_up == IsPartialDict({"messages": expected})
        assert reply.content == "Sunny."

    @pytest.mark.parametrize("mixed", [False, True], ids=["client-only", "mixed-tools"])
    @pytest.mark.parametrize("trimmed", [False, True], ids=["full", "trimmed"])
    @pytest.mark.parametrize("queued", [False, True], ids=["no-queue", "queued-input"])
    async def test_resumes_signed_client_tool_handoff(
        self,
        context: Context,
        weather: FunctionTool,
        tool_turn: list[ContentBlock],
        mixed: bool,
        trimmed: bool,
        queued: bool,
    ) -> None:
        api = MessagesStub()
        client_tool = ToolUseBlock(type="tool_use", id="client_1", name="lookup", input={"city": "Paris"})
        thinking, local_tool = tool_turn
        api.reply([thinking, *([local_tool] if mixed else []), client_tool], stop="tool_use")
        api.reply([TextBlock(type="text", text="Done.")])
        tools = await weather.schemas(context)
        await context.send(ModelRequest([TextInput("Weather in Paris?")]))

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client).create()
            response = await _call(client, context, tools)
            await context.send(response)
            if mixed:
                await context.send(await weather(response.tool_calls.calls[0], context))
            # The executor's handoff repeats the pending call with the arguments
            # approved by tool middleware; it is not a second model response.
            await context.send(
                ModelResponse(
                    tool_calls=ToolCallsEvent([
                        ToolCallEvent(id="client_1", name="lookup", arguments='{"city":"Lyon"}')
                    ]),
                    response_force=True,
                )
            )
            await context.send(
                ToolResultsEvent([
                    ToolResultEvent(parent_id="client_1", name="lookup", result=ToolResult(TextInput("Found."))),
                ])
            )
            if queued:
                await context.send(DrainedModelRequest([TextInput("Queued follow-up")], origin="user"))
            log = EventLogWriter(MemoryKnowledgeStore())
            await log.persist(context.stream.id, list(await context.stream.history.get_events()))
            reloaded = await _load_replay_history(log, context)
            await context.stream.history.replace(reloaded)
            if trimmed and queued:
                _, queued_only = await SlidingWindowPolicy(max_events=2).apply([], reloaded, context)
                [request] = queued_only
                assert isinstance(request, DrainedModelRequest)
                with pytest.raises(ValueError, match="without the tool results"):
                    await _call(client, context, tools, history=queued_only)
                assert len(api.requests) == 1
                await context.stream.history.replace(queued_only)
                with pytest.raises(ValueError, match="without the tool results"):
                    await _call(client, context, tools, history=queued_only)
                assert len(api.requests) == 1
                await context.stream.history.replace(reloaded)
                if mixed:
                    filtered = [event for event in reloaded if not isinstance(event, ToolResultEvent)]
                    with pytest.raises(ValueError, match="without the tool results"):
                        await _call(client, context, tools, history=filtered)
                    assert len(api.requests) == 1
            if trimmed:
                _, history = await SlidingWindowPolicy(max_events=3 if queued else 2).apply([], reloaded, context)
                handoff, results = history[:2]
                assert isinstance(handoff, ModelResponse) and handoff.response_force
                assert isinstance(results, ToolResultsEvent)
                # Even if the unfiltered stream still holds the response, the
                # client must not bypass the assembled history to retrieve it.
                with pytest.raises(ValueError, match="without the original assistant response"):
                    await _call(client, context, tools, history=history)
                assert len(api.requests) == 1
                return
            await _call(client, context, tools, history=reloaded)

        assistant_blocks = [
            block.model_dump(mode="json", exclude_unset=True) for block in (tool_turn if mixed else [thinking])
        ]
        assistant_blocks.append({"type": "tool_use", "id": "client_1", "name": "lookup", "input": {"city": "Lyon"}})
        client_result = {"type": "tool_result", "tool_use_id": "client_1", "content": "Found."}
        local_result = {"type": "tool_result", "tool_use_id": "toolu_1", "content": "Sunny in Paris."}
        assert api.requests[-1] == IsPartialDict({
            "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "content": assistant_blocks},
                {"role": "user", "content": [client_result, *([local_result] if mixed else [])]},
                *([{"role": "user", "content": "Queued follow-up"}] if queued else []),
            ]
        })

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

    @pytest.mark.parametrize("max_events", [2, 3], ids=["drops-response", "keeps-response"])
    async def test_trimming_keeps_signed_tool_round_only_with_its_response(
        self, context: Context, weather: FunctionTool, tool_turn: list[ContentBlock], max_events: int
    ) -> None:
        api = MessagesStub()
        api.reply(tool_turn, stop="tool_use")
        api.reply([TextBlock(type="text", text="A new answer.")])
        tools = await weather.schemas(context)
        policy = SlidingWindowPolicy(max_events=max_events)

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client).create()
            await _run_weather_tool(client, context, weather, tools)
            await context.send(ModelRequest([TextInput("New question")]))
            _, trimmed = await policy.apply([], list(await context.stream.history.get_events()), context)
            await _call(client, context, tools, history=trimmed)

        _, follow_up = api.requests
        expected = _expected_weather_messages(tool_turn)[1:] if max_events == 3 else []
        expected.append({"role": "user", "content": "New question"})
        assert follow_up == IsPartialDict({"messages": expected})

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
    async def test_replays_two_tool_rounds_and_next_user_turn(
        self, context: Context, weather: FunctionTool, tool_turn: list[ContentBlock], streaming: bool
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
        tools = await weather.schemas(context)

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client, streaming=streaming).create()
            await _run_weather_tool(client, context, weather, tools)
            await _finish_weather_tool(await _call(client, context, tools), context, weather)
            await context.send(await _call(client, context, tools))
            await context.send(ModelRequest([TextInput("And tomorrow?")]))
            await _call(client, context, tools)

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
    @pytest.mark.parametrize("edited", [False, True], ids=["unchanged", "edited-final"])
    async def test_replays_paused_text_and_server_tool_once_on_next_turn(
        self, context: Context, streaming: bool, thinking: bool, edited: bool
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
            response = await _call(client, context, tools)
            assert response.content == "After search."
            if edited:
                response.message = ModelMessage("Edited final prose.")
                completed[-1] = TextBlock(type="text", text="Edited final prose.")
            await context.send(response)
            await context.send(ModelRequest([TextInput("And tomorrow?")]))
            log = EventLogWriter(MemoryKnowledgeStore())
            await log.persist(context.stream.id, await context.stream.history.get_events())
            history = await _load_replay_history(log, context)
            await _call(client, context, tools, history=history)

        assert [event.file_id for event in history if isinstance(event, AnthropicContainerUploadEvent)] == ["file_1"]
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

    @pytest.mark.parametrize("before_response", [False, True], ids=["during-response", "before-response"])
    async def test_service_view_does_not_split_replay_group(self, context: Context, before_response: bool) -> None:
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
                if before_response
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
            log = EventLogWriter(MemoryKnowledgeStore())
            await log.persist(context.stream.id, await context.stream.history.get_events())
            await _call(client, context, [], history=await _load_replay_history(log, context))

        assert api.requests[-1] == IsPartialDict({
            "messages": [
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": [first.model_dump(mode="json")]},
                {"role": "user", "content": "Second question"},
                {"role": "assistant", "content": [second.model_dump(mode="json")]},
                {"role": "user", "content": "Follow-up"},
            ]
        })

    @pytest.mark.parametrize("interruption", ["error", "eof"])
    async def test_interrupted_stream_does_not_replay_observed_server_call(
        self, context: Context, interruption: Literal["error", "eof"]
    ) -> None:
        api = MessagesStub()
        api.first_stream_interruption = interruption
        api.reply([
            RedactedThinkingBlock(type="redacted_thinking", data="opaque"),
            ServerToolUseBlock(type="server_tool_use", id="srvtoolu_1", name="web_search", input={"query": "A"}),
            WebSearchToolResultBlock(type="web_search_tool_result", tool_use_id="srvtoolu_1", content=[]),
            ContainerUploadBlock(type="container_upload", file_id="file_1"),
        ])
        api.reply([TextBlock(type="text", text="Done.")])
        tools = await WebSearchTool().schemas(context)
        await context.send(ModelRequest([TextInput("First question")]))

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client, streaming=True, thinking=False).create()
            error, message = (
                (APIError, "Interrupted") if interruption == "error" else (httpx2.RemoteProtocolError, "message_stop")
            )
            with pytest.raises(error, match=message):
                await _call(client, context, tools)
            history = list(await context.stream.history.get_events())
            assert any(isinstance(event, BuiltinToolCallEvent) for event in history)
            # No completed assistant turn exists. Even after reload, a window
            # on its observations must widen to the request that started the call.
            log = EventLogWriter(MemoryKnowledgeStore())
            await log.persist(context.stream.id, history)
            reloaded = await _load_replay_history(log, context)
            assert any(isinstance(event, AnthropicServerToolCallObservation) for event in reloaded)
            policy = SlidingWindowPolicy(max_events=1)
            _, trimmed = await policy.apply([], reloaded, context)
            await _call(client, context, tools, history=trimmed)

        assert api.requests[-1] == IsPartialDict({"messages": [{"role": "user", "content": "First question"}]})

    @pytest.mark.parametrize("signed_b", [False, True], ids=["plain-b", "signed-b"])
    async def test_lost_response_does_not_replay_its_observations_after_reload(
        self, context: Context, signed_b: bool
    ) -> None:
        api = MessagesStub()
        api.reply(
            [
                RedactedThinkingBlock(type="redacted_thinking", data="opaque"),
                ServerToolUseBlock(type="server_tool_use", id="srvtoolu_a", name="web_search", input={"query": "A"}),
                WebSearchToolResultBlock(type="web_search_tool_result", tool_use_id="srvtoolu_a", content=[]),
                TextBlock(type="text", text="A"),
            ],
            message_id="msg_repeated",
        )
        blocks_b: list[ContentBlock] = [TextBlock(type="text", text="B")]
        if signed_b:
            blocks_b.insert(0, ThinkingBlock(type="thinking", thinking="B", signature="sig-B"))
        api.reply(blocks_b, message_id="msg_repeated")
        api.reply([TextBlock(type="text", text="Done.")])
        await context.send(ModelRequest([TextInput("Question")]))
        tools = await WebSearchTool().schemas(context)

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client).create()
            # A's observations remain, but the response with its replay blocks is lost.
            response_a = await _call(client, context, tools)
            response_b = await _call(client, context, tools)
            assert response_a.response_id == response_b.response_id == "msg_repeated"
            await context.send(response_b)
            await context.send(ModelRequest([TextInput("Follow-up")]))
            log = EventLogWriter(MemoryKnowledgeStore())
            await log.persist(context.stream.id, await context.stream.history.get_events())
            reloaded = await _load_replay_history(log, context)
            assert any(isinstance(event, AnthropicServerToolCallObservation) for event in reloaded)
            assert any(isinstance(event, AnthropicServerToolResultObservation) for event in reloaded)
            assert any(isinstance(event, AnthropicRedactedThinkingObservation) for event in reloaded)
            await _call(client, context, tools, history=reloaded)

        _, _, next_turn = api.requests
        assert next_turn == IsPartialDict({
            "messages": [
                {"role": "user", "content": "Question"},
                {
                    "role": "assistant",
                    "content": [block.model_dump(mode="json", exclude_none=True) for block in blocks_b],
                },
                {"role": "user", "content": "Follow-up"},
            ]
        })

    async def test_lost_response_does_not_replay_local_result_after_reload(self, context: Context) -> None:
        api = MessagesStub()
        api.reply(
            [ToolUseBlock(type="tool_use", id="toolu_a", name="weather", input={})],
            stop="tool_use",
            message_id="msg_repeated",
        )
        api.reply([TextBlock(type="text", text="B")], message_id="msg_repeated")
        api.reply([TextBlock(type="text", text="Done.")])
        await context.send(ModelRequest([TextInput("Question")]))

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client).create()
            response_a = await _call(client, context, [])
            response_b = await _call(client, context, [])
            assert response_a.response_id == response_b.response_id == "msg_repeated"
            [call] = response_a.tool_calls.calls
            await context.send(
                ToolResultsEvent(
                    results=[
                        ToolResultEvent(
                            parent_id=call.id,
                            name=call.name,
                            result=ToolResult("A's lost round"),
                        )
                    ]
                )
            )
            await context.send(response_b)
            await context.send(ModelRequest([TextInput("Follow-up")]))
            log = EventLogWriter(MemoryKnowledgeStore())
            await log.persist(context.stream.id, await context.stream.history.get_events())
            reloaded = await _load_replay_history(log, context)
            [results] = [event for event in reloaded if isinstance(event, ToolResultsEvent)]
            assert [result.parent_id for result in results.results] == [call.id]
            await _call(client, context, [], history=reloaded)

        assert api.requests[-1] == IsPartialDict({
            "messages": [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": [{"type": "text", "text": "B"}]},
                {"role": "user", "content": "Follow-up"},
            ]
        })

    async def test_does_not_send_an_isolated_results_batch(self, context: Context) -> None:
        api = MessagesStub()
        api.reply([TextBlock(type="text", text="Done")])
        results = ToolResultsEvent(
            results=[ToolResultEvent(parent_id="missing", name="weather", result=ToolResult("Orphan"))]
        )
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            with pytest.raises(ValueError, match="without a replayable conversation"):
                await _call(_config(http_client).create(), context, [], history=[results])

        assert not api.requests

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
        [raw] = await EventLogWriter(store).load(context.stream.id)
        assert raw.type_name == "ag2.config.anthropic.events.AnthropicThinkingEvent"
        legacy = AnthropicThinkingEvent.from_dict(raw.data)
        await context.send(ModelRequest([TextInput("Weather in Paris?")]))

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client).create()
            response = ModelResponse(tool_calls=(await _call(client, context, tools)).tool_calls)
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

    async def test_legacy_split_snapshot_does_not_replace_response_with_same_provider_id(
        self, context: Context
    ) -> None:
        api = MessagesStub()
        api.reply([TextBlock(type="text", text="Done.")])
        history = [
            ModelRequest([TextInput("Question")]),
            await _load_legacy_split_snapshot(context),
            ModelResponse(message=ModelMessage("B"), response_id="msg_repeated"),
        ]

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client).create()
            await _call(client, context, [], history=history)

        assert api.requests[0] == IsPartialDict({
            "messages": [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": [{"type": "text", "text": "B"}]},
            ]
        })

    async def test_compaction_does_not_drop_later_tool_round_after_legacy_snapshot(
        self, context: Context, weather: FunctionTool, tool_turn: list[ContentBlock]
    ) -> None:
        api = MessagesStub()
        api.reply(tool_turn[1:], stop="tool_use", message_id="msg_repeated")
        api.reply([TextBlock(type="text", text="Done.")])
        tools = await weather.schemas(context)
        await context.send(ModelRequest([TextInput("Question")]))
        await context.send(await _load_legacy_split_snapshot(context))

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client).create()
            await _finish_weather_tool(await _call(client, context, tools), context, weather)
            await context.send(ModelRequest([TextInput("Follow-up")]))
            log = EventLogWriter(MemoryKnowledgeStore())
            await log.persist(context.stream.id, await context.stream.history.get_events())
            compacted = await TailWindowCompact(target=3).compact(
                await _load_replay_history(log, context), context, store=None
            )
            await _call(client, context, tools, history=compacted)

        expected = _expected_weather_messages(tool_turn[1:])[1:]
        expected.append({"role": "user", "content": "Follow-up"})
        assert api.requests[-1] == IsPartialDict({"messages": expected})

    @pytest.mark.parametrize("streaming", [False, True], ids=["json", "sse"])
    @pytest.mark.parametrize("remove_all", [False, True], ids=["rewritten", "removed"])
    async def test_replay_honors_edited_response_text(
        self, context: Context, streaming: bool, remove_all: bool
    ) -> None:
        thinking = ThinkingBlock(type="thinking", thinking="", signature="sig-original")
        payload = "out-of-band payload"
        api = MessagesStub()
        api.reply([thinking, TextBlock(type="text", text=payload), TextBlock(type="text", text="Clean prose")])
        api.reply([TextBlock(type="text", text="Done.")])
        await context.send(ModelRequest([TextInput("Question")]))

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client, streaming=streaming).create()
            response = await _call(client, context, [])
            # Simulate middleware removing a payload that precedes the final prose block.
            assert response.content == f"{payload}Clean prose"
            response.message = None if remove_all else ModelMessage(response.content.removeprefix(payload))
            await context.send(response)
            await context.send(ModelRequest([TextInput("Follow-up")]))
            store = MemoryKnowledgeStore()
            log = EventLogWriter(store)
            await log.persist(context.stream.id, await context.stream.history.get_events())
            await _call(client, context, [], history=await _load_replay_history(log, context))
            durable_log = await store.read(f"{LOG_PREFIX}{context.stream.id}.jsonl")
            assert durable_log is not None and payload not in durable_log

        content = [thinking.model_dump(mode="json")]
        if not remove_all:
            content.append({"type": "text", "text": "Clean prose"})
        assert api.requests[-1] == IsPartialDict({
            "messages": [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": content},
                {"role": "user", "content": "Follow-up"},
            ]
        })

    @pytest.mark.parametrize("streaming", [False, True], ids=["json", "sse"])
    @pytest.mark.parametrize("reload", [False, True], ids=["in-memory", "jsonl"])
    @pytest.mark.parametrize(
        "edit",
        [
            "unchanged",
            "boundaries",
            "rewrite",
            "remove",
            "insert",
            "remove-and-insert",
            "reorder",
            "reorder-prefix",
            "duplicate-with-empty",
        ],
    )
    async def test_replays_edited_multipart_text_without_removing_unchanged_native_blocks(
        self,
        context: Context,
        streaming: bool,
        reload: bool,
        edit: str,
    ) -> None:
        obsolete = CitationCharLocation(
            type="char_location",
            cited_text="Obsolete evidence.",
            document_index=0,
            document_title=None,
            start_char_index=0,
            end_char_index=18,
        )
        retained = obsolete.model_copy(update={"cited_text": "Retained evidence.", "document_index": 1})
        paused = TextBlock(type="text", text="Earlier pause slice.")
        first = TextBlock(type="text", text="First ", citations=[obsolete])
        second = TextBlock(type="text", text="second.")
        third = TextBlock(type="text", text="Third.", citations=[retained])
        signed = ThinkingBlock(type="thinking", thinking="Check the source.", signature="sig-multipart")
        api = MessagesStub()
        api.reply([paused], stop="pause_turn")
        api.reply([first, signed, second, third])
        api.reply([TextBlock(type="text", text="Done.")])

        expected: list[ContentBlock] = [first, signed, second, third]
        await context.send(ModelRequest([TextInput("Question")]))
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client, streaming=streaming).create()
            response = await _call(client, context, [])
            if edit == "boundaries":
                response.message = MultipartModelMessage(["First", " second.", "Third."])
                expected = [
                    TextBlock(type="text", text="First"),
                    signed,
                    TextBlock(type="text", text=" second."),
                    third,
                ]
                assert response.content == "First second.Third."
            elif edit == "rewrite":
                response.message = MultipartModelMessage(["One.", "Two.", "Third."])
                expected = [TextBlock(type="text", text="One."), signed, TextBlock(type="text", text="Two."), third]
            elif edit == "remove":
                response.message = MultipartModelMessage(["second.", "Third."])
                expected = [signed, second, third]
            elif edit == "insert":
                response.message = MultipartModelMessage(["Start.", "First ", "second.", "Third.", "End."])
                expected = [TextBlock(type="text", text="Start."), *expected, TextBlock(type="text", text="End.")]
            elif edit == "remove-and-insert":
                response.message = MultipartModelMessage(["second.", "Third.", "End."])
                expected = [signed, second, third, TextBlock(type="text", text="End.")]
            elif edit == "reorder":
                response.message = MultipartModelMessage(["Third.", "second.", "First "])
                expected = [
                    TextBlock(type="text", text="Third."),
                    signed,
                    second,
                    TextBlock(type="text", text="First "),
                ]
            elif edit == "reorder-prefix":
                response.message = MultipartModelMessage(["second.", "First ", "Third."])
                expected = [second, signed, TextBlock(type="text", text="First "), third]
            elif edit == "duplicate-with-empty":
                response.message = MultipartModelMessage(["First ", "", "First "])
                fresh = TextBlock(type="text", text="First ")
                expected = [fresh, signed, fresh]

            await context.send(response)
            history = await context.stream.history.get_events()
            if reload:
                store = MemoryKnowledgeStore()
                log = EventLogWriter(store)
                await log.persist(context.stream.id, history)
                history = await _load_replay_history(log, context)
                durable_log = await store.read(f"{LOG_PREFIX}{context.stream.id}.jsonl")
                assert durable_log is not None
                assert ("Obsolete evidence." in durable_log) == (edit in ("unchanged", "insert"))
                assert ("Retained evidence." in durable_log) == (edit not in ("reorder", "duplicate-with-empty"))
            await _call(client, context, [], history=[*history, ModelRequest([TextInput("Follow-up")])])

        _, _, follow_up = api.requests
        assert follow_up == IsPartialDict({
            "messages": [
                {"role": "user", "content": "Question"},
                {
                    "role": "assistant",
                    "content": [block.model_dump(mode="json", exclude_unset=True) for block in [paused, *expected]],
                },
                {"role": "user", "content": "Follow-up"},
            ]
        })

    @pytest.mark.parametrize("streaming", [False, True], ids=["json", "sse"])
    @pytest.mark.parametrize("reload", [False, True], ids=["in-memory", "jsonl"])
    @pytest.mark.parametrize(
        ("first_text", "edited_parts", "expected_order"),
        [
            pytest.param("A", ["B", "B"], ["B", "signed", "last"], id="replacement-matches-unchanged-slot"),
            pytest.param("B", ["B"], ["B", "signed"], id="ambiguous-duplicate-removal"),
            pytest.param("B", ["B", "B", "C"], ["first", "signed", "last", "C"], id="insert-after-fixed-duplicates"),
            pytest.param("", ["", "B", "B"], ["signed", "B", "B"], id="native-empty-does-not-shift-citation"),
        ],
    )
    async def test_replays_edited_duplicate_text_without_misplacing_citations(
        self,
        context: Context,
        streaming: bool,
        reload: bool,
        first_text: str,
        edited_parts: list[str],
        expected_order: list[str],
    ) -> None:
        left = CitationCharLocation(
            type="char_location",
            cited_text="Left evidence.",
            document_index=0,
            document_title=None,
            start_char_index=0,
            end_char_index=14,
        )
        right = left.model_copy(update={"cited_text": "Right evidence.", "document_index": 1})
        signed = ThinkingBlock(type="thinking", thinking="Check the source.", signature="sig-duplicates")
        first = TextBlock(type="text", text=first_text, citations=[left])
        last = TextBlock(type="text", text="B", citations=[right])
        api = MessagesStub()
        api.reply([first, signed, last])
        api.reply([TextBlock(type="text", text="Done.")])

        await context.send(ModelRequest([TextInput("Question")]))
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client, streaming=streaming).create()
            response = await _call(client, context, [])
            response.message = (
                MultipartModelMessage(edited_parts) if len(edited_parts) > 1 else ModelMessage(edited_parts[0])
            )
            await context.send(response)
            history = await context.stream.history.get_events()
            if reload:
                store = MemoryKnowledgeStore()
                log = EventLogWriter(store)
                await log.persist(context.stream.id, history)
                history = await _load_replay_history(log, context)
                durable_log = await store.read(f"{LOG_PREFIX}{context.stream.id}.jsonl")
                assert durable_log is not None
                assert ("Left evidence." in durable_log) == ("first" in expected_order)
                assert ("Right evidence." in durable_log) == ("last" in expected_order)
            await _call(client, context, [], history=[*history, ModelRequest([TextInput("Follow-up")])])

        expected_blocks = {
            "first": first.model_dump(mode="json", exclude_unset=True),
            "signed": signed.model_dump(mode="json"),
            "last": last.model_dump(mode="json", exclude_unset=True),
            "B": {"type": "text", "text": "B"},
            "C": {"type": "text", "text": "C"},
        }
        _, follow_up = api.requests
        assert follow_up["messages"] == [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": [expected_blocks[block] for block in expected_order]},
            {"role": "user", "content": "Follow-up"},
        ]

    async def test_jsonl_replay_drops_citations_when_an_equal_length_edit_removes_a_duplicate(
        self, context: Context
    ) -> None:
        left = CitationCharLocation(
            type="char_location",
            cited_text="Left evidence.",
            document_index=0,
            document_title=None,
            start_char_index=0,
            end_char_index=14,
        )
        right = left.model_copy(update={"cited_text": "Right evidence.", "document_index": 1})
        api = MessagesStub()
        api.reply([
            TextBlock(type="text", text="A", citations=[left]),
            TextBlock(type="text", text="A", citations=[right]),
            TextBlock(type="text", text="B"),
        ])
        api.reply([TextBlock(type="text", text="Done.")])

        await context.send(ModelRequest([TextInput("Question")]))
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client).create()
            response = await _call(client, context, [])
            response.message = MultipartModelMessage(["A", "B", "C"])
            await context.send(response)
            store = MemoryKnowledgeStore()
            log = EventLogWriter(store)
            await log.persist(context.stream.id, await context.stream.history.get_events())
            history = await _load_replay_history(log, context)
            await _call(client, context, [], history=[*history, ModelRequest([TextInput("Follow-up")])])

        _, follow_up = api.requests
        assert follow_up["messages"] == [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": [{"type": "text", "text": part} for part in ("A", "B", "C")]},
            {"role": "user", "content": "Follow-up"},
        ]
        saved = await store.read(f"{LOG_PREFIX}{context.stream.id}.jsonl")
        assert saved is not None and "Left evidence." not in saved and "Right evidence." not in saved

    async def test_empty_edited_reply_is_not_replayed_after_jsonl_reload(self, context: Context) -> None:
        api = MessagesStub()
        api.reply([TextBlock(type="text", text="Part one"), TextBlock(type="text", text="Part two")])
        api.reply([TextBlock(type="text", text="Done.")])
        await context.send(ModelRequest([TextInput("Question")]))
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client, thinking=False).create()
            response = await _call(client, context, [])
            response.message = ModelMessage("")
            await context.send(response)
            await context.send(ModelRequest([TextInput("Follow-up")]))
            log = EventLogWriter(MemoryKnowledgeStore())
            await log.persist(context.stream.id, await context.stream.history.get_events())
            await _call(client, context, [], history=await _load_replay_history(log, context))

        assert api.requests[-1] == IsPartialDict({
            "messages": [
                {"role": "user", "content": "Question"},
                {"role": "user", "content": "Follow-up"},
            ]
        })

    @pytest.mark.parametrize("streaming", [False, True], ids=["json", "sse"])
    async def test_replay_honors_edited_and_added_tool_calls(
        self, context: Context, weather: FunctionTool, tool_turn: list[ContentBlock], streaming: bool
    ) -> None:
        api = MessagesStub()
        api.reply(
            [
                *tool_turn,
                ToolUseBlock(type="tool_use", id="toolu_removed", name="weather", input={"city": "removed marker"}),
            ],
            stop="tool_use",
        )
        api.reply([TextBlock(type="text", text="Done.")])
        tools = await weather.schemas(context)
        await context.send(ModelRequest([TextInput("Check the weather.")]))

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client, streaming=streaming).create()
            response = await _call(client, context, tools)
            original, _ = response.tool_calls.calls
            original.arguments = '{"city":"Lyon"}'
            original.vendor_metadata = {"caller": {"type": "direct"}, "toolset_name": "forecast"}
            added = ToolCallEvent(id="toolu_added", name="weather", arguments='{"city":"Lille"}')
            response.tool_calls.calls[:] = [original, added]
            await context.send(response)
            await context.send(ToolResultsEvent(results=[await weather(call, context) for call in (original, added)]))
            store = MemoryKnowledgeStore()
            log = EventLogWriter(store)
            await log.persist(context.stream.id, await context.stream.history.get_events())
            await _call(client, context, tools, history=await _load_replay_history(log, context))
            durable_log = await store.read(f"{LOG_PREFIX}{context.stream.id}.jsonl")
            assert durable_log is not None and "removed marker" not in durable_log and "Paris" not in durable_log

        assert api.requests[-1] == IsPartialDict({
            "messages": [
                {"role": "user", "content": "Check the weather."},
                {
                    "role": "assistant",
                    "content": [
                        tool_turn[0].model_dump(mode="json"),
                        {
                            "type": "tool_use",
                            "id": original.id,
                            "name": "weather",
                            "input": {"city": "Lyon"},
                            "caller": {"type": "direct"},
                            "toolset_name": "forecast",
                        },
                        {"type": "tool_use", "id": added.id, "name": "weather", "input": {"city": "Lille"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": original.id,
                            "content": "Sunny in Lyon.",
                            "toolset_name": "forecast",
                        },
                        {"type": "tool_result", "tool_use_id": added.id, "content": "Sunny in Lille."},
                    ],
                },
            ]
        })

    @pytest.mark.parametrize("replace", [False, True], ids=["removed", "replaced"])
    async def test_jsonl_does_not_retain_stale_tool_vendor_metadata(
        self, context: Context, weather: FunctionTool, tool_turn: list[ContentBlock], replace: bool
    ) -> None:
        api = MessagesStub()
        original = ToolUseBlock(
            type="tool_use",
            id="toolu_1",
            name="weather",
            input={"city": "Paris"},
            caller=ServerToolCaller(type="code_execution_20250825", tool_id="stale-caller-id"),
            toolset_name="stale-toolset-name",
        )
        api.reply([tool_turn[0], original], stop="tool_use")
        api.reply([TextBlock(type="text", text="Done.")])
        tools = await weather.schemas(context)
        await context.send(ModelRequest([TextInput("Check the weather.")]))
        updated = {"caller": {"type": "direct"}, "toolset_name": "forecast"} if replace else {}

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client).create()
            response = await _call(client, context, tools)
            [call] = response.tool_calls.calls
            call.vendor_metadata = updated
            await _finish_weather_tool(response, context, weather)
            store = MemoryKnowledgeStore()
            log = EventLogWriter(store)
            await log.persist(context.stream.id, await context.stream.history.get_events())
            durable_log = await store.read(f"{LOG_PREFIX}{context.stream.id}.jsonl")
            assert durable_log is not None
            assert "stale-caller-id" not in durable_log and "stale-toolset-name" not in durable_log
            await _call(client, context, tools, history=await _load_replay_history(log, context))

        _, follow_up = api.requests
        wire_call = original.model_dump(mode="json", exclude={"caller", "toolset_name"}) | updated
        wire_result = {"type": "tool_result", "tool_use_id": "toolu_1", "content": "Sunny in Paris."}
        if replace:
            wire_result["toolset_name"] = "forecast"
        assert follow_up == IsPartialDict({
            "messages": [
                {"role": "user", "content": "Check the weather."},
                {"role": "assistant", "content": [tool_turn[0].model_dump(mode="json"), wire_call]},
                {"role": "user", "content": [wire_result]},
            ]
        })

    async def test_invalid_edited_arguments_do_not_restore_native_input(
        self, context: Context, weather: FunctionTool, tool_turn: list[ContentBlock]
    ) -> None:
        api = MessagesStub()
        api.reply(tool_turn, stop="tool_use")
        api.reply([TextBlock(type="text", text="Done.")])
        tools = await weather.schemas(context)
        await context.send(ModelRequest([TextInput("Check the weather.")]))

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(api)) as http_client:
            client = _config(http_client).create()
            response = await _call(client, context, tools)
            [call] = response.tool_calls.calls
            call.arguments = "null"
            await context.send(response)
            await context.send(ToolResultsEvent([ToolErrorEvent.from_call(call, ValueError("Invalid arguments"))]))
            await _call(client, context, tools)

        assert api.requests[-1] == IsPartialDict({
            "messages": [
                {"role": "user", "content": "Check the weather."},
                {
                    "role": "assistant",
                    "content": [
                        tool_turn[0].model_dump(mode="json"),
                        {"type": "tool_use", "id": call.id, "name": "weather", "input": {}},
                    ],
                },
                {
                    "role": "user",
                    "content": [IsPartialDict({"type": "tool_result", "tool_use_id": call.id, "is_error": True})],
                },
            ]
        })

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
            log = EventLogWriter(MemoryKnowledgeStore())
            await log.persist(context.stream.id, await context.stream.history.get_events())
            compacted = await TailWindowCompact(target=3).compact(
                await _load_replay_history(log, context), context, store=None
            )
            await _call(client, context, tools, history=compacted)

        _, follow_up = api.requests
        assert follow_up == IsPartialDict({"messages": _expected_weather_messages(tool_turn)})
