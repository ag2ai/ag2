# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from dirty_equals import IsPartialDict
from fast_depends.pydantic import PydanticSerializer

from ag2 import Agent, Context, MemoryStream, ToolResult
from ag2.config.bedrock import BedrockReasoningEvent, BedrockReasoningResponse
from ag2.events import (
    BaseEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    StatusObservation,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.policies.sliding_window import SlidingWindowPolicy
from ag2.tools import tool
from test.config.bedrock._helpers import FakeBedrock, ask, make_converse_response


def get_weather(city: str) -> str:
    return "sunny"


def _get_weather_with_queued_input(city: str, context: Context) -> str:
    context.enqueue("And tomorrow?", origin="user")
    return "sunny"


class ToolRoundTripBedrock(FakeBedrock):
    """Replay a scripted tool round, then answer on every subsequent request."""

    async def _converse(self, request: web.Request) -> web.StreamResponse:
        await self._record(request)
        if len(self.requests) == 1:
            return web.json_response(self.response)
        return web.json_response(make_converse_response(content=[{"text": "Sunny."}]))

    async def _converse_stream(self, request: web.Request) -> web.StreamResponse:
        if self.requests:
            self.stream_events = [
                ("messageStart", {"role": "assistant"}),
                ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "Sunny."}}),
                ("contentBlockStop", {"contentBlockIndex": 0}),
                ("messageStop", {"stopReason": "end_turn"}),
            ]
        return await super()._converse_stream(request)


def _script_tool_round(fake: ToolRoundTripBedrock, *, streaming: bool) -> None:
    if not streaming:
        fake.response = make_converse_response(
            stop_reason="tool_use",
            content=[
                {"reasoningContent": {"reasoningText": {"text": "I should call it.", "signature": "sig-abc"}}},
                {"text": "Let me check."},
                {"reasoningContent": {"redactedContent": "YWJjZGVm"}},
                {"toolUse": {"toolUseId": "tu_1", "name": "get_weather", "input": {"city": "Paris"}}},
            ],
        )
        return
    signed = [{"text": "I should "}, {"text": "call it."}, {"signature": "sig-"}, {"signature": "abc"}]
    redacted = [{"redactedContent": "YWJjZA=="}, {"redactedContent": "ZWY="}]
    fake.stream_events = [
        ("messageStart", {"role": "assistant"}),
        *[("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": delta}}) for delta in signed],
        ("contentBlockStop", {"contentBlockIndex": 0}),
        ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"text": "Let me "}}),
        ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"text": "check."}}),
        ("contentBlockStop", {"contentBlockIndex": 1}),
        *[("contentBlockDelta", {"contentBlockIndex": 2, "delta": {"reasoningContent": delta}}) for delta in redacted],
        ("contentBlockStop", {"contentBlockIndex": 2}),
        (
            "contentBlockStart",
            {"contentBlockIndex": 3, "start": {"toolUse": {"toolUseId": "tu_1", "name": "get_weather"}}},
        ),
        ("contentBlockDelta", {"contentBlockIndex": 3, "delta": {"toolUse": {"input": '{"city": "Paris"}'}}}),
        ("contentBlockStop", {"contentBlockIndex": 3}),
        ("messageStop", {"stopReason": "tool_use"}),
    ]


class DropOriginalRequest:
    name = "drop_original_request"

    async def apply(
        self, prompts: list[str], events: list[BaseEvent], context: Context
    ) -> tuple[list[str], list[BaseEvent]]:
        return prompts, [
            event
            for event in events
            if not isinstance(event, ModelRequest) or event.parts != [TextInput("Weather in Paris?")]
        ]


class RedactDuringToolRound:
    name = "redact_during_tool_round"

    async def apply(
        self, prompts: list[str], events: list[BaseEvent], context: Context
    ) -> tuple[list[str], list[BaseEvent]]:
        if not any(isinstance(event, ToolResultsEvent) for event in events):
            return prompts, events
        return prompts, [
            ModelRequest([TextInput("masked")])
            if isinstance(event, ModelRequest) and event.parts == [TextInput("Original private message")]
            else event
            for event in events
        ]


@pytest.mark.asyncio
class TestBedrockReasoningReplay:
    @pytest.mark.parametrize("streaming", [False, True])
    async def test_tool_round_preserves_prefix_and_mixed_block_order(self, streaming: bool) -> None:
        fake = ToolRoundTripBedrock()
        _script_tool_round(fake, streaming=streaming)
        stream = MemoryStream()
        async with TestServer(fake.app()) as server:
            fake.url = str(server.make_url("")).rstrip("/")
            config = fake.config(
                streaming=streaming,
                additional_model_request_fields={"thinking": {"type": "enabled", "budget_tokens": 2000}},
            )
            agent = Agent("weather", config=config, tools=[get_weather])
            await agent.ask("Weather in Paris?", stream=stream)

        first, follow_up = fake.requests
        assert follow_up.body["messages"] == [
            *first.body["messages"],
            {
                "role": "assistant",
                "content": [
                    {"reasoningContent": {"reasoningText": {"text": "I should call it.", "signature": "sig-abc"}}},
                    {"text": "Let me check."},
                    {"reasoningContent": {"redactedContent": "YWJjZGVm"}},
                    {"toolUse": {"toolUseId": "tu_1", "name": "get_weather", "input": {"city": "Paris"}}},
                ],
            },
            {
                "role": "user",
                "content": [{"toolResult": {"toolUseId": "tu_1", "content": [{"text": "sunny"}]}}],
            },
        ]
        [event] = await stream.history.where(BedrockReasoningResponse).all()
        assert event.replay_blocks == [
            {"reasoningContent": {"reasoningText": {"text": "I should call it.", "signature": "sig-abc"}}},
            {"text": "Let me check."},
            {"reasoningContent": {"redactedContent": b"abcdef"}},
            IsPartialDict({"toolUse": IsPartialDict({"toolUseId": "tu_1", "name": "get_weather"})}),
        ]
        assert BedrockReasoningResponse.from_dict(json.loads(json.dumps(event.to_dict()))) == event

    @pytest.mark.parametrize("transparent", [False, True])
    async def test_does_not_restore_prefix_removed_by_window(self, transparent: bool) -> None:
        fake = ToolRoundTripBedrock()
        _script_tool_round(fake, streaming=False)
        async with TestServer(fake.app()) as server:
            fake.url = str(server.make_url("")).rstrip("/")
            agent = Agent("weather", config=fake.config(), tools=[get_weather])
            agent.add_policy(SlidingWindowPolicy(max_events=2, transparent=transparent))

            with pytest.raises(ValueError, match="Cannot replay the active Bedrock reasoning tool round"):
                await agent.ask("Weather in Paris?")

        assert len(fake.requests) == 1

    async def test_does_not_send_unredacted_prefix_when_user_input_is_queued(self) -> None:
        fake = ToolRoundTripBedrock()
        _script_tool_round(fake, streaming=False)
        async with TestServer(fake.app()) as server:
            fake.url = str(server.make_url("")).rstrip("/")
            agent = Agent(
                "weather", config=fake.config(), tools=[tool(_get_weather_with_queued_input, name="get_weather")]
            )
            agent.add_policy(RedactDuringToolRound())

            with pytest.raises(ValueError, match="Cannot replay the active Bedrock reasoning tool round"):
                await agent.ask("Original private message")

        assert len(fake.requests) == 1

    async def test_queued_input_is_appended_without_losing_the_active_tool_result(self) -> None:
        fake = ToolRoundTripBedrock()
        _script_tool_round(fake, streaming=False)
        async with TestServer(fake.app()) as server:
            fake.url = str(server.make_url("")).rstrip("/")
            agent = Agent(
                "weather", config=fake.config(), tools=[tool(_get_weather_with_queued_input, name="get_weather")]
            )
            await agent.ask("Weather in Paris?")

        _, follow_up = fake.requests
        assert follow_up.body["messages"][-1] == {
            "role": "user",
            "content": [
                {"toolResult": {"toolUseId": "tu_1", "content": [{"text": "sunny"}]}},
                {"text": "And tomorrow?"},
            ],
        }

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_window_cannot_turn_an_active_tool_follow_up_into_a_new_request(self, streaming: bool) -> None:
        fake = ToolRoundTripBedrock()
        _script_tool_round(fake, streaming=streaming)
        async with TestServer(fake.app()) as server:
            fake.url = str(server.make_url("")).rstrip("/")
            agent = Agent(
                "weather",
                config=fake.config(streaming=streaming),
                tools=[tool(_get_weather_with_queued_input, name="get_weather")],
            )
            agent.add_policy(SlidingWindowPolicy(max_events=1))

            with pytest.raises(ValueError, match="Cannot replay the active Bedrock reasoning tool round"):
                await agent.ask("Weather in Paris?")

        assert len(fake.requests) == 1

    async def test_legacy_replay_event_keeps_the_visible_answer(self, bedrock: FakeBedrock) -> None:
        old_event = BedrockReasoningEvent.from_dict({"blocks": [{"reasoningText": {"text": "private"}}]})
        await bedrock.config().create()(
            [
                ModelRequest([TextInput("Weather in Paris?")]),
                old_event,
                ModelResponse(message=ModelMessage("Sunny.")),
                ModelRequest([TextInput("And tomorrow?")]),
            ],
            Context(stream=MemoryStream()),
            tools=[],
            response_schema=None,
            serializer=PydanticSerializer(),
        )

        assert bedrock.body == {
            "messages": [
                {"role": "user", "content": [{"text": "Weather in Paris?"}]},
                {"role": "assistant", "content": [{"text": "Sunny."}]},
                {"role": "user", "content": [{"text": "And tomorrow?"}]},
            ]
        }

    async def test_legacy_replay_keeps_its_pairing_across_a_status_observation(self, bedrock: FakeBedrock) -> None:
        stream = MemoryStream()
        await stream.history.replace([
            ModelRequest([TextInput("Weather in Paris?")]),
            BedrockReasoningEvent.from_dict({"blocks": [{"reasoningText": {"text": "private"}}]}),
            StatusObservation([TextInput("Checking")], source="test"),
            ModelResponse(
                message=ModelMessage("Sunny."),
                tool_calls=ToolCallsEvent([ToolCallEvent(id="tu_1", name="get_weather", arguments="{}")]),
            ),
            ToolResultsEvent([ToolResultEvent(result=ToolResult("sunny"), parent_id="tu_1", name="get_weather")]),
        ])
        await Agent("weather", config=bedrock.config()).ask("And tomorrow?", stream=stream)

        assert bedrock.body == {
            "messages": [
                {"role": "user", "content": [{"text": "Weather in Paris?"}, {"text": "Checking"}]},
                {"role": "assistant", "content": [{"text": "Sunny."}]},
                {"role": "user", "content": [{"text": "And tomorrow?"}]},
            ]
        }

    async def test_policy_edit_from_number_to_boolean_is_not_replayed(self) -> None:
        fake = ToolRoundTripBedrock()
        fake.response = make_converse_response(
            stop_reason="tool_use",
            content=[
                {"reasoningContent": {"reasoningText": {"text": "Check.", "signature": "sig"}}},
                {"toolUse": {"toolUseId": "tu_1", "name": "check", "input": {"flag": 1}}},
            ],
        )
        async with TestServer(fake.app()) as server:
            fake.url = str(server.make_url("")).rstrip("/")
            client = fake.config().create()
            context = Context(stream=MemoryStream())
            request = ModelRequest([TextInput("Check the flag")])
            serializer = PydanticSerializer()
            response = await client([request], context, tools=[], response_schema=None, serializer=serializer)
            [call] = response.tool_calls.calls
            call.arguments = '{"flag": true}'
            results = ToolResultsEvent([ToolResultEvent(result=ToolResult("ok"), parent_id=call.id, name=call.name)])

            with pytest.raises(ValueError, match="Cannot replay the active Bedrock reasoning tool round"):
                await client(
                    [request, response, results], context, tools=[], response_schema=None, serializer=serializer
                )

        assert len(fake.requests) == 1

    @pytest.mark.parametrize("missing_event", ["messageStop", "reasoning block stop"])
    async def test_incomplete_stream_does_not_return_calls_to_execute(self, missing_event: str) -> None:
        fake = ToolRoundTripBedrock()
        _script_tool_round(fake, streaming=True)
        if missing_event == "messageStop":
            fake.stream_events = [(kind, frame) for kind, frame in fake.stream_events if kind != "messageStop"]
        else:
            fake.stream_events = [
                (kind, frame)
                for kind, frame in fake.stream_events
                if not (kind == "contentBlockStop" and frame.get("contentBlockIndex") == 0)
                and frame.get("delta", {}).get("reasoningContent", {}).get("signature") != "abc"
            ]
        async with TestServer(fake.app()) as server:
            fake.url = str(server.make_url("")).rstrip("/")
            with pytest.raises(ValueError, match="Incomplete Bedrock ConverseStream response"):
                await ask(fake.config(streaming=True))

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_reasoning_round_with_unsupported_citations_fails_locally(self, streaming: bool) -> None:
        fake = ToolRoundTripBedrock()
        _script_tool_round(fake, streaming=streaming)
        if streaming:
            text_stop = fake.stream_events.index(("contentBlockStop", {"contentBlockIndex": 1}))
            fake.stream_events.insert(
                text_stop, ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"citation": {"title": "Forecast"}}})
            )
        else:
            fake.response["output"]["message"]["content"].insert(
                2, {"citationsContent": {"content": [{"text": "Forecast"}], "citations": []}}
            )
        async with TestServer(fake.app()) as server:
            fake.url = str(server.make_url("")).rstrip("/")
            with pytest.raises(ValueError, match="Unsupported Bedrock reasoning response content: citation"):
                await ask(fake.config(streaming=streaming))

    async def test_invalid_streamed_tool_json_is_not_parsed_as_a_completed_round(self) -> None:
        fake = ToolRoundTripBedrock()
        _script_tool_round(fake, streaming=True)
        fake.stream_events = [
            (kind, {"contentBlockIndex": 3, "delta": {"toolUse": {"input": '{"city":'}}})
            if kind == "contentBlockDelta" and "toolUse" in frame["delta"]
            else (kind, frame)
            for kind, frame in fake.stream_events
        ]
        async with TestServer(fake.app()) as server:
            fake.url = str(server.make_url("")).rstrip("/")
            with pytest.raises(ValueError, match="Invalid Bedrock ConverseStream tool input"):
                await ask(fake.config(streaming=True))

    async def test_closed_tool_round_drops_stale_reasoning_and_paired_tool_blocks(self) -> None:
        fake = ToolRoundTripBedrock()
        _script_tool_round(fake, streaming=False)
        stream = MemoryStream()
        async with TestServer(fake.app()) as server:
            fake.url = str(server.make_url("")).rstrip("/")
            agent = Agent("weather", config=fake.config(), tools=[get_weather])
            await agent.ask("Weather in Paris?", stream=stream)
            # Keep the old tool round, but not the user message it was bound to.
            agent.add_policy(DropOriginalRequest())
            await agent.ask("And tomorrow?", stream=stream)

        assert fake.requests[-1].body["messages"] == [
            {"role": "user", "content": [{"text": "Please continue."}]},
            {"role": "assistant", "content": [{"text": "Let me check."}, {"text": "Sunny."}]},
            {"role": "user", "content": [{"text": "And tomorrow?"}]},
        ]
