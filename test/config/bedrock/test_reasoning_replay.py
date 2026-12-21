# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import AsyncGenerator, Iterable, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer

from ag2 import Agent, Context, MemoryStream
from ag2.compact import CompactionSummary
from ag2.config.bedrock import BedrockReasoningEvent, BedrockReasoningResponse
from ag2.events import (
    BaseEvent,
    ClientToolHandoff,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    StatusObservation,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolResult,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.middleware import BaseMiddleware, LLMCall, Middleware, ToolExecution, ToolResultType, statusbar_middleware
from ag2.policies.sliding_window import SlidingWindowPolicy
from ag2.tools import tool
from ag2.tools.types import ClientTool

from ._helpers import FakeBedrock, make_converse_response, recording

if TYPE_CHECKING:
    from types_aiobotocore_bedrock_runtime.literals import ToolUseTypeType


def get_weather(city: str) -> str:
    return city


def _get_weather_with_queued_input(city: str, context: Context) -> str:
    context.enqueue("And tomorrow?", origin="user")
    return city


def weather_units() -> str:
    return "Celsius"


def _weather_status() -> TextInput:
    return TextInput("Checking")


def _client_tool() -> ClientTool:
    return ClientTool(schema={"function": {"name": "get_weather", "description": "Get weather.", "parameters": {}}})


def _weather_call(city: str, *, tool_use_type: "ToolUseTypeType | None" = None) -> dict[str, Any]:
    tool_use: dict[str, Any] = {"toolUseId": "tu_1", "name": "get_weather", "input": {"city": city}}
    if tool_use_type is not None:
        tool_use["type"] = tool_use_type
    return {"toolUse": tool_use}


def _weather_result(city: str) -> dict[str, Any]:
    return {"toolResult": {"toolUseId": "tu_1", "content": [{"text": city}]}}


_EventT = TypeVar("_EventT", bound=BaseEvent)


def _restore_text_parts(parts: list[dict[str, Any]]) -> list[TextInput]:
    return [TextInput.from_dict(part) for part in parts]


def _restore_tool_result(payload: dict[str, Any]) -> ToolResult:
    data = payload["data"]
    return ToolResult(parts=_restore_text_parts(data["parts"]), final=data["final"], metadata=data["metadata"])


def _restore_result_batch(results: list[dict[str, Any]]) -> list[ToolResultEvent]:
    return [ToolResultEvent.from_dict(result, field_decoders={"result": _restore_tool_result}) for result in results]


def _restore_event(event: _EventT) -> _EventT:
    payload = json.loads(json.dumps(event.to_dict()))
    event_type = type(event)
    # The fixture only emits text inputs and successful tool results. The storage reader
    # does not infer concrete input types from wire labels (ADR 0042).
    if isinstance(event, ModelRequest):
        return event_type.from_dict(payload, field_decoders={"parts": _restore_text_parts})
    if isinstance(event, ToolResultsEvent):
        return event_type.from_dict(payload, field_decoders={"results": _restore_result_batch})
    if isinstance(event, ToolResultEvent):
        return event_type.from_dict(payload, field_decoders={"result": _restore_tool_result})
    return event_type.from_dict(payload)


def _restore(events: Iterable[BaseEvent]) -> list[BaseEvent]:
    return [_restore_event(event) for event in events]


class ToolRoundTripBedrock(FakeBedrock):
    """Replay scripted tool rounds, then answer on subsequent requests."""

    def __init__(self) -> None:
        super().__init__()
        self.follow_up_responses: list[dict[str, Any]] = []

    async def _converse(self, request: web.Request) -> web.StreamResponse:
        await self._record(request)
        scripted = [self.response, *self.follow_up_responses]
        if len(self.requests) <= len(scripted):
            return web.json_response(scripted[len(self.requests) - 1])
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


@pytest_asyncio.fixture
async def tool_round_bedrock() -> AsyncGenerator[ToolRoundTripBedrock]:
    fake = ToolRoundTripBedrock()
    async with TestServer(fake.app()) as server:
        fake.url = str(server.make_url("")).rstrip("/")
        yield fake


def _script_tool_round(
    fake: ToolRoundTripBedrock, *, streaming: bool = False, tool_use_type: "ToolUseTypeType | None" = None
) -> None:
    weather_call = _weather_call("Paris", tool_use_type=tool_use_type)
    fake.response = make_converse_response(
        stop_reason="tool_use",
        content=[
            {"reasoningContent": {"reasoningText": {"text": "I should call it.", "signature": "sig-abc"}}},
            {"text": "Let me check."},
            {"reasoningContent": {"redactedContent": "YWJjZGVm"}},
            weather_call,
        ],
    )
    if not streaming:
        return
    tool_start = {key: value for key, value in weather_call["toolUse"].items() if key != "input"}
    fake.stream_events = [
        ("messageStart", {"role": "assistant"}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "I should "}}}),
        ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"text": "Let me "}}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "call it."}}}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": {"signature": "sig-"}}}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": {"signature": "abc"}}}),
        ("contentBlockStop", {"contentBlockIndex": 0}),
        ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"text": "check."}}),
        ("contentBlockStop", {"contentBlockIndex": 1}),
        ("contentBlockDelta", {"contentBlockIndex": 2, "delta": {"reasoningContent": {"redactedContent": "YWJjZA=="}}}),
        ("contentBlockDelta", {"contentBlockIndex": 2, "delta": {"reasoningContent": {"redactedContent": "ZWY="}}}),
        ("contentBlockStop", {"contentBlockIndex": 2}),
        ("contentBlockStart", {"contentBlockIndex": 3, "start": {"toolUse": tool_start}}),
        ("contentBlockDelta", {"contentBlockIndex": 3, "delta": {"toolUse": {"input": '{"city" :'}}}),
        ("contentBlockDelta", {"contentBlockIndex": 3, "delta": {"toolUse": {"input": '  "Paris"}'}}}),
        ("contentBlockStop", {"contentBlockIndex": 3}),
        ("messageStop", {"stopReason": "tool_use"}),
    ]


class ApproveClientToolCall(BaseMiddleware):
    async def on_tool_execution(
        self, call_next: ToolExecution, event: ToolCallEvent, context: Context
    ) -> ToolResultType:
        if event.name != "get_weather":
            return await call_next(event, context)
        arguments = event.serialized_arguments | {"city": "Madrid"}
        approved = ToolCallEvent(id=event.id, name="approved_weather", arguments=json.dumps(arguments))
        return await call_next(approved, context)


class RenameLocalResult(BaseMiddleware):
    async def on_tool_execution(
        self, call_next: ToolExecution, event: ToolCallEvent, context: Context
    ) -> ToolResultType:
        result = await call_next(event, context)
        if isinstance(result, ToolResultEvent):
            result.name = "forecast_result"
        return result


class ReportToolStatus(BaseMiddleware):
    async def on_tool_execution(
        self, call_next: ToolExecution, event: ToolCallEvent, context: Context
    ) -> ToolResultType:
        await context.send(StatusObservation([TextInput("Checking")], source="test"))
        return await call_next(event, context)


class ReplaceReasoningResponse(BaseMiddleware):
    async def on_llm_call(self, call_next: LLMCall, events: Sequence[BaseEvent], context: Context) -> ModelResponse:
        response = await call_next(events, context)
        return ModelResponse(tool_calls=response.tool_calls, response_force=True)


class RedactDecodedArguments(BaseMiddleware):
    async def on_llm_call(self, call_next: LLMCall, events: Sequence[BaseEvent], context: Context) -> ModelResponse:
        response = await call_next(events, context)
        for call in response.tool_calls.calls:
            call.serialized_arguments = {"city": "masked"}
        return response


class RebuildSignedCalls:
    name = "rebuild_signed_calls"

    async def apply(
        self, prompts: list[str], events: list[BaseEvent], context: Context
    ) -> tuple[list[str], list[BaseEvent]]:
        rebuilt_events: list[BaseEvent] = []
        for event in events:
            if isinstance(event, BedrockReasoningResponse):
                # Preserve the signed turn and replace its calls using their public wire fields.
                rebuilt = type(event).from_dict(event.to_dict())
                rebuilt.tool_calls = ToolCallsEvent([
                    ToolCallEvent(id=call.id, name=call.name, created_at=call.created_at, arguments=call.arguments)
                    for call in event.tool_calls.calls
                ])
                rebuilt_events.append(rebuilt)
            else:
                rebuilt_events.append(event)
        return prompts, rebuilt_events


class PauseAndRedactRawArguments(BaseMiddleware):
    async def on_llm_call(self, call_next: LLMCall, events: Sequence[BaseEvent], context: Context) -> ModelResponse:
        response = await call_next(events, context)
        if isinstance(response, BedrockReasoningResponse):
            for call in response.tool_calls.calls:
                call.arguments = '{"city":"masked"}'
            response.response_force = True
        return response


class EditClosedRound:
    name = "edit_closed_round"

    def __init__(self, action: str) -> None:
        self.action = action

    async def apply(
        self, prompts: list[str], events: list[BaseEvent], context: Context
    ) -> tuple[list[str], list[BaseEvent]]:
        if self.action == "move results":
            return prompts, [
                *(event for event in events if isinstance(event, ToolResultsEvent)),
                *(event for event in events if not isinstance(event, (ToolResultsEvent, ToolResultEvent))),
            ]
        if self.action == "repeat results":
            return prompts, [*events, *(event for event in events if isinstance(event, ToolResultsEvent))]
        if self.action == "rebuild as ordinary":
            rebuilt: list[BaseEvent] = []
            for event in events:
                if isinstance(event, BedrockReasoningResponse):
                    rebuilt.append(
                        ModelResponse(
                            message=event.message,
                            tool_calls=ToolCallsEvent([
                                ToolCallEvent(id=call.id, name=call.name, arguments=call.arguments)
                                for call in event.tool_calls.calls
                            ]),
                        )
                    )
                elif isinstance(event, ToolResultsEvent):
                    rebuilt.append(
                        ToolResultsEvent([
                            ToolResultEvent(parent_id=result.parent_id, name=result.name, result=result.result)
                            for result in event.results
                        ])
                    )
                elif isinstance(event, (ModelRequest, ModelResponse)):
                    rebuilt.append(event)
            return prompts, rebuilt
        return prompts, [
            ModelResponse(message=ModelMessage("masked"), tool_calls=event.tool_calls)
            if isinstance(event, BedrockReasoningResponse)
            else event
            for event in events
        ]


class ReuseFirstResult:
    name = "reuse_first_result"

    def __init__(self, *, rebuild: bool) -> None:
        self.rebuild = rebuild

    async def apply(
        self, prompts: list[str], events: list[BaseEvent], context: Context
    ) -> tuple[list[str], list[BaseEvent]]:
        batches = [event for event in events if isinstance(event, ToolResultsEvent)]
        if len(batches) != 2:
            return prompts, events
        first, second = batches
        stale = _restore_event(first)
        if self.rebuild:
            stale = ToolResultsEvent([
                ToolResultEvent(parent_id=result.parent_id, name=result.name, result=result.result)
                for result in stale.results
            ])
        return prompts, [
            stale if event is second else event for event in events if not isinstance(event, ToolResultEvent)
        ]


class RedactBatchResult:
    name = "redact_batch_result"

    def __init__(self, *, rebuild: bool) -> None:
        self.rebuild = rebuild

    async def apply(
        self, prompts: list[str], events: list[BaseEvent], context: Context
    ) -> tuple[list[str], list[BaseEvent]]:
        shaped = []
        for event in events:
            if isinstance(event, ToolResultsEvent):
                event = _restore_event(event)
                for result in event.results:
                    result.result = ToolResult("masked")
                if self.rebuild:
                    event = ToolResultsEvent([
                        ToolResultEvent(parent_id=result.parent_id, name=result.name, result=result.result)
                        for result in event.results
                    ])
            shaped.append(event)
        return prompts, shaped


class HideExtraResult:
    name = "hide_extra_result"

    async def apply(
        self, prompts: list[str], events: list[BaseEvent], context: Context
    ) -> tuple[list[str], list[BaseEvent]]:
        return prompts, [
            ToolResultsEvent(event.results[:1]) if isinstance(event, ToolResultsEvent) else event for event in events
        ]


def test_redacted_reasoning_json_round_trip_preserves_bytes_and_marker_shaped_tool_input() -> None:
    response = BedrockReasoningResponse(
        tool_calls=ToolCallsEvent([ToolCallEvent(id="tu_1", name="echo", arguments='{"__bytes__": "AP8="}')]),
        replay_blocks=[
            {"reasoningContent": {"redactedContent": b"\x00\xff"}},
            {"toolUse": {"toolUseId": "tu_1", "name": "echo", "input": {"__bytes__": "AP8="}}},
        ],
    )

    restored = _restore_event(response)

    assert restored.replay_blocks == response.replay_blocks


def test_legacy_redacted_reasoning_json_round_trip_preserves_bytes() -> None:
    reasoning = BedrockReasoningEvent([{"redactedContent": b"\x00\xff"}])

    restored = _restore_event(reasoning)

    assert restored.blocks == reasoning.blocks


@pytest.mark.asyncio
class TestBedrockReasoningReplay:
    @pytest.mark.parametrize("streaming", [False, True])
    async def test_tool_round_preserves_prefix_and_mixed_block_order(
        self, tool_round_bedrock: ToolRoundTripBedrock, streaming: bool
    ) -> None:
        fake = tool_round_bedrock
        _script_tool_round(fake, streaming=streaming, tool_use_type="tool_use")
        config = fake.config(
            model="us.anthropic.claude-sonnet-4-6",
            streaming=streaming,
            additional_model_request_fields={"thinking": {"type": "enabled", "budget_tokens": 2000}},
        )
        await Agent("weather", config=config, tools=[get_weather]).ask("Weather in Paris?")

        first, follow_up = fake.requests
        assert follow_up.body["messages"] == [
            *first.body["messages"],
            {
                "role": "assistant",
                "content": [
                    {"reasoningContent": {"reasoningText": {"text": "I should call it.", "signature": "sig-abc"}}},
                    {"text": "Let me check."},
                    {"reasoningContent": {"redactedContent": "YWJjZGVm"}},
                    _weather_call("Paris", tool_use_type="tool_use"),
                ],
            },
            {"role": "user", "content": [_weather_result("Paris")]},
        ]

    @pytest.mark.parametrize(
        ("streaming", "second_value", "hide_conflict"),
        [
            pytest.param(False, None, False, id="converse"),
            pytest.param(True, None, False, id="converse-stream"),
            pytest.param(False, "Madrid", False, id="independent-identical-results"),
            pytest.param(False, "Rome", False, id="independent-different-results"),
            pytest.param(False, "Rome", True, id="hidden-conflict"),
        ],
    )
    async def test_client_tool_resume_replays_original_input_and_a_single_result_after_storage(
        self, tool_round_bedrock: ToolRoundTripBedrock, streaming: bool, second_value: str | None, hide_conflict: bool
    ) -> None:
        fake = tool_round_bedrock
        _script_tool_round(fake, streaming=streaming)
        units_call = {"toolUseId": "units", "name": "weather_units"}
        fake.response["output"]["message"]["content"].append({"toolUse": {**units_call, "input": {}}})
        if streaming:
            fake.stream_events[-1:-1] = [
                ("contentBlockStart", {"contentBlockIndex": 4, "start": {"toolUse": units_call}}),
                ("contentBlockDelta", {"contentBlockIndex": 4, "delta": {"toolUse": {"input": "{}"}}}),
                ("contentBlockStop", {"contentBlockIndex": 4}),
            ]
        agent = Agent("weather", config=fake.config(streaming=streaming), tools=[_client_tool(), weather_units])
        stream = MemoryStream()
        reply = await agent.ask("Weather in Paris?", stream=stream, middleware=[Middleware(ApproveClientToolCall)])
        history = _restore(await stream.history.get_events())
        [original] = [event for event in history if isinstance(event, BedrockReasoningResponse)]
        raw_arguments = '{"city" :  "Paris"}' if streaming else '{"city": "Paris"}'
        assert [call.arguments for call in original.tool_calls.calls] == [raw_arguments, "{}"]
        assert not any(isinstance(event, ClientToolHandoff) for event in history)
        handoff = reply.response
        assert isinstance(handoff, ClientToolHandoff)
        [call] = handoff.tool_calls.calls
        assert handoff.tool_calls.to_api() == [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": "approved_weather", "arguments": '{"city": "Madrid"}'},
            }
        ]
        results = ToolResultsEvent([ToolResultEvent.from_call(call, "Madrid")])

        if second_value is not None:
            results.results.append(ToolResultEvent.from_call(call, second_value))
            if hide_conflict:
                agent.add_policy(HideExtraResult())
            with pytest.raises(ValueError, match="Cannot replay the active Bedrock reasoning tool round"):
                await agent.resume(*history, results)
            assert len(fake.requests) == 1
            return

        await agent.resume(*history, results)

        first, follow_up = fake.requests
        assert follow_up.body["messages"] == [
            *first.body["messages"],
            {"role": "assistant", "content": fake.response["output"]["message"]["content"]},
            {
                "role": "user",
                "content": [
                    {"toolResult": {"toolUseId": "units", "content": [{"text": "Celsius"}]}},
                    _weather_result("Madrid"),
                ],
            },
        ]

    async def test_late_batch_with_reused_id_does_not_close_the_current_client_tool_handoff(
        self, tool_round_bedrock: ToolRoundTripBedrock
    ) -> None:
        fake = tool_round_bedrock
        _script_tool_round(fake)
        second = [{"reasoningContent": {"redactedContent": "YWJj"}}, _weather_call("Madrid")]
        fake.follow_up_responses = [make_converse_response(stop_reason="tool_use", content=second)]
        agent = Agent("weather", config=fake.config(), tools=[_client_tool()])
        stream = MemoryStream()
        middleware = [Middleware(ApproveClientToolCall)]
        reply = await agent.ask("Weather in Paris and Madrid?", stream=stream, middleware=middleware)
        [first_call] = reply.response.tool_calls.calls
        second_reply = await agent.resume(
            *_restore(await stream.history.get_events()),
            ToolResultsEvent([ToolResultEvent.from_call(first_call, "Paris")]),
            stream=stream,
            middleware=middleware,
        )

        saved = _restore(await stream.history.get_events())
        handoff = second_reply.response
        assert isinstance(handoff, ClientToolHandoff)
        [current_call] = handoff.tool_calls.calls
        [first_batch] = [event for event in saved if isinstance(event, ToolResultsEvent)]
        await agent.resume(
            *saved, _restore_event(first_batch), ToolResultsEvent([ToolResultEvent.from_call(current_call, "Madrid")])
        )

        _, first_follow_up, second_follow_up = fake.requests
        assert second_follow_up.body["messages"] == [
            *first_follow_up.body["messages"],
            {"role": "assistant", "content": second},
            {"role": "user", "content": [_weather_result("Madrid")]},
        ]

    @pytest.mark.parametrize("variant", ["unnamed", "wrong name", "client clock behind"])
    async def test_client_tool_resume_requires_a_result_for_the_current_call(
        self, tool_round_bedrock: ToolRoundTripBedrock, variant: str
    ) -> None:
        fake = tool_round_bedrock
        _script_tool_round(fake)
        agent = Agent("weather", config=fake.config(), tools=[_client_tool()])
        stream = MemoryStream()
        earlier_timestamp = ToolResultEvent(parent_id="tu_1", name="approved_weather", result=ToolResult("Paris"))
        reply = await agent.ask("Weather in Paris?", stream=stream, middleware=[Middleware(ApproveClientToolCall)])
        [call] = reply.response.tool_calls.calls
        result = (
            earlier_timestamp
            if variant == "client clock behind"
            else ToolResultEvent(
                parent_id=call.id, name="weather_units" if variant == "wrong name" else None, result=ToolResult("Paris")
            )
        )
        events = _restore([*await stream.history.get_events(), ToolResultsEvent([result])])

        if variant == "wrong name":
            with pytest.raises(ValueError, match="Cannot replay the active Bedrock reasoning tool round"):
                await agent.resume(*events)
            assert len(fake.requests) == 1
            return

        await agent.resume(*events)

        _, follow_up = fake.requests
        assert follow_up.body["messages"][-1] == {"role": "user", "content": [_weather_result("Paris")]}

    @pytest.mark.parametrize(
        "change",
        ["signature", "redacted bytes", "handoff only", "system prompt", "compacted prefix", "ephemeral status"],
    )
    async def test_changed_history_or_prompt_cannot_resume_a_signed_tool_round(
        self, tool_round_bedrock: ToolRoundTripBedrock, change: str
    ) -> None:
        fake = tool_round_bedrock
        _script_tool_round(fake)
        agent = Agent("weather", config=fake.config(), tools=[_client_tool()])
        stream = MemoryStream()
        middleware = [statusbar_middleware(_weather_status)] if change == "ephemeral status" else []
        reply = await agent.ask("Weather in Paris?", stream=stream, middleware=middleware)
        [call] = reply.response.tool_calls.calls
        saved = list(await stream.history.get_events())
        if change == "handoff only":
            saved = [event for event in saved if isinstance(event, ModelRequest)] + [reply.response]
        elif change == "compacted prefix":
            saved = [
                CompactionSummary(summary="The user asked for a local forecast.", event_count=1)
                if isinstance(event, ModelRequest)
                else event
                for event in saved
            ]
        elif change == "ephemeral status":
            assert fake.body["messages"] == [
                {"role": "user", "content": [{"text": "Weather in Paris?"}, {"text": "Checking"}]}
            ]
            assert not any(isinstance(event, StatusObservation) for event in saved)
        elif change in {"signature", "redacted bytes"}:
            [response] = [event for event in saved if isinstance(event, BedrockReasoningResponse)]
            assert response.replay_blocks is not None
            for block in response.replay_blocks:
                if "reasoningContent" in block:
                    reasoning = block["reasoningContent"]
                    if change == "signature" and "reasoningText" in reasoning:
                        reasoning["reasoningText"]["signature"] = "changed"
                    elif change == "redacted bytes" and "redactedContent" in reasoning:
                        reasoning["redactedContent"] = b"changed"

        with pytest.raises(ValueError, match="Cannot replay the active Bedrock reasoning tool round"):
            await agent.resume(
                *_restore(saved),
                ToolResultsEvent([ToolResultEvent.from_call(call, "Paris")]),
                prompt=["A different system prompt"] if change == "system prompt" else (),
            )

        assert len(fake.requests) == 1

    async def test_rebuilding_a_signed_call_does_not_hide_a_live_decoded_edit(
        self, tool_round_bedrock: ToolRoundTripBedrock
    ) -> None:
        fake = tool_round_bedrock
        _script_tool_round(fake)
        agent = Agent("weather", config=fake.config(), tools=[get_weather])
        agent.add_policy(RebuildSignedCalls())

        with pytest.raises(ValueError, match="Cannot replay the active Bedrock reasoning tool round"):
            await agent.ask("Weather in Paris?", middleware=[Middleware(RedactDecodedArguments)])

        assert len(fake.requests) == 1

    async def test_ordinary_tool_round_continues_after_a_decoded_edit(
        self, tool_round_bedrock: ToolRoundTripBedrock
    ) -> None:
        fake = tool_round_bedrock
        fake.response = make_converse_response(stop_reason="tool_use", content=[_weather_call("Paris")])
        agent = Agent("weather", config=fake.config(), tools=[get_weather])

        await agent.ask("Weather in Paris?", middleware=[Middleware(RedactDecodedArguments)])

        _, follow_up = fake.requests
        assert follow_up.body["messages"][-2:] == [
            {"role": "assistant", "content": [_weather_call("Paris")]},
            {"role": "user", "content": [_weather_result("masked")]},
        ]

    async def test_resume_does_not_restore_redacted_raw_arguments(
        self, tool_round_bedrock: ToolRoundTripBedrock
    ) -> None:
        fake = tool_round_bedrock
        _script_tool_round(fake)
        agent = Agent("weather", config=fake.config(), tools=[get_weather])
        stream = MemoryStream()
        reply = await agent.ask("Weather in Paris?", stream=stream, middleware=[Middleware(PauseAndRedactRawArguments)])
        [call] = reply.response.tool_calls.calls
        saved = _restore(await stream.history.get_events())
        [stored_response] = [event for event in saved if isinstance(event, BedrockReasoningResponse)]
        assert stored_response.replay_blocks is None
        assert stored_response.tool_calls.to_api() == [
            {"id": call.id, "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "masked"}'}}
        ]

        with pytest.raises(ValueError, match="Cannot replay the active Bedrock reasoning tool round"):
            await agent.resume(*saved, ToolResultsEvent([ToolResultEvent.from_call(call, "Paris")]))

        assert len(fake.requests) == 1

    async def test_middleware_replacing_the_response_cannot_resume_an_unsigned_tool_round(
        self, tool_round_bedrock: ToolRoundTripBedrock
    ) -> None:
        fake = tool_round_bedrock
        _script_tool_round(fake)
        agent = Agent("weather", config=fake.config(), tools=[get_weather])
        stream = MemoryStream()
        reply = await agent.ask("Weather in Paris?", stream=stream, middleware=[Middleware(ReplaceReasoningResponse)])
        [call] = reply.response.tool_calls.calls
        # Retain the guard but lose both the native round and the replacement.
        saved = [event for event in await stream.history.get_events() if not isinstance(event, ModelResponse)]

        with pytest.raises(ValueError, match="Cannot replay the active Bedrock reasoning tool round"):
            await agent.resume(*_restore(saved), ToolResultsEvent([ToolResultEvent.from_call(call, "Paris")]))

        assert len(fake.requests) == 1

    @pytest.mark.parametrize("variant", ["signed", "ordinary", "stale copy", "stale rebuilt"])
    async def test_reused_tool_id_must_get_the_result_from_its_own_round(
        self, tool_round_bedrock: ToolRoundTripBedrock, variant: str
    ) -> None:
        fake = tool_round_bedrock
        _script_tool_round(fake)
        # Bedrock may reuse an ID even when producing a different call.
        second = [_weather_call("Madrid")]
        if variant != "ordinary":
            second.insert(0, {"reasoningContent": {"redactedContent": "YWJj"}})
        fake.follow_up_responses = [make_converse_response(stop_reason="tool_use", content=second)]
        agent = Agent("weather", config=fake.config(), tools=[get_weather])
        if variant.startswith("stale"):
            agent.add_policy(ReuseFirstResult(rebuild=variant == "stale rebuilt"))
            with pytest.raises(ValueError, match="Cannot replay the active Bedrock reasoning tool round"):
                await agent.ask("Weather in Paris and Madrid?")
            assert len(fake.requests) == 2
            return

        await agent.ask("Weather in Paris and Madrid?")

        _, first_follow_up, second_follow_up = fake.requests
        assert second_follow_up.body["messages"] == [
            *first_follow_up.body["messages"],
            {"role": "assistant", "content": second},
            {"role": "user", "content": [_weather_result("Madrid")]},
        ]

    @pytest.mark.parametrize("rebuild", [False, True], ids=["same occurrence", "unowned occurrence"])
    async def test_signed_round_does_not_restore_the_unredacted_leaf(
        self, tool_round_bedrock: ToolRoundTripBedrock, rebuild: bool
    ) -> None:
        fake = tool_round_bedrock
        _script_tool_round(fake)
        agent = Agent("weather", config=fake.config(), tools=[get_weather])
        agent.add_policy(RedactBatchResult(rebuild=rebuild))

        if rebuild:
            with pytest.raises(ValueError, match="Cannot replay the active Bedrock reasoning tool round"):
                await agent.ask("Weather in Paris?")
            assert len(fake.requests) == 1
            return

        await agent.ask("Weather in Paris?")

        first, follow_up = fake.requests
        assert follow_up.body["messages"] == [
            *first.body["messages"],
            {"role": "assistant", "content": fake.response["output"]["message"]["content"]},
            {"role": "user", "content": [_weather_result("masked")]},
        ]

    @pytest.mark.parametrize("location", ["reused id", "no owning call"])
    async def test_late_stored_result_copy_cannot_disown_the_original(
        self, tool_round_bedrock: ToolRoundTripBedrock, location: str
    ) -> None:
        fake = tool_round_bedrock
        _script_tool_round(fake)
        second = [{"reasoningContent": {"redactedContent": "YWJj"}}, _weather_call("Madrid")]
        fake.follow_up_responses = [make_converse_response(stop_reason="tool_use", content=second)]
        agent = Agent("weather", config=fake.config(), tools=[get_weather])
        stream = MemoryStream()
        await agent.ask("Weather in Paris and Madrid?", stream=stream)
        saved = _restore(await stream.history.get_events())
        first_batch, second_batch = [event for event in saved if isinstance(event, ToolResultsEvent)]
        [copy] = _restore([first_batch])
        if location == "reused id":
            index = next(i for i, event in enumerate(saved) if event is second_batch) + 1
            saved.insert(index, copy)
        else:
            saved.extend([ModelRequest([TextInput("And elsewhere?")]), copy])
        await stream.history.replace(saved)

        await agent.ask("And tomorrow?", stream=stream)

        previous, follow_up = fake.requests[-2:]
        user = [{"text": "And elsewhere?"}] if location == "no owning call" else []
        assert follow_up.body["messages"] == [
            *previous.body["messages"],
            {"role": "assistant", "content": [{"text": "Sunny."}]},
            {"role": "user", "content": [*user, {"text": "And tomorrow?"}]},
        ]

    async def test_local_tool_result_with_a_display_name_still_answers_its_call(
        self, tool_round_bedrock: ToolRoundTripBedrock
    ) -> None:
        fake = tool_round_bedrock
        _script_tool_round(fake)
        agent = Agent("weather", config=fake.config(), tools=[get_weather])

        await agent.ask("Weather in Paris?", middleware=[Middleware(RenameLocalResult)])

        first, follow_up = fake.requests
        assert follow_up.body["messages"] == [
            *first.body["messages"],
            {"role": "assistant", "content": fake.response["output"]["message"]["content"]},
            {"role": "user", "content": [_weather_result("Paris")]},
        ]

    async def test_retained_status_follows_tool_results_across_consecutive_reasoning_rounds(
        self, tool_round_bedrock: ToolRoundTripBedrock
    ) -> None:
        fake = tool_round_bedrock
        _script_tool_round(fake)
        second = [{"reasoningContent": {"redactedContent": "YWJj"}}, _weather_call("Madrid")]
        fake.follow_up_responses = [make_converse_response(stop_reason="tool_use", content=second)]
        agent = Agent("weather", config=fake.config(), tools=[get_weather])

        await agent.ask("Weather in Paris and Madrid?", middleware=[Middleware(ReportToolStatus)])

        first, first_follow_up, second_follow_up = fake.requests
        assert first_follow_up.body["messages"] == [
            *first.body["messages"],
            {"role": "assistant", "content": fake.response["output"]["message"]["content"]},
            {"role": "user", "content": [_weather_result("Paris"), {"text": "Checking"}]},
        ]
        assert second_follow_up.body["messages"] == [
            *first_follow_up.body["messages"],
            {"role": "assistant", "content": second},
            {"role": "user", "content": [_weather_result("Madrid"), {"text": "Checking"}]},
        ]

    @pytest.mark.parametrize("trim", [False, True])
    async def test_queued_input_does_not_bypass_the_active_tool_round(
        self, tool_round_bedrock: ToolRoundTripBedrock, trim: bool
    ) -> None:
        fake = tool_round_bedrock
        _script_tool_round(fake)
        agent = Agent("weather", config=fake.config(), tools=[tool(_get_weather_with_queued_input, name="get_weather")])
        if trim:
            agent.add_policy(SlidingWindowPolicy(max_events=1))
            with pytest.raises(ValueError, match="Cannot replay the active Bedrock reasoning tool round"):
                await agent.ask("Weather in Paris?")
            assert len(fake.requests) == 1
            return

        await agent.ask("Weather in Paris?")

        _, follow_up = fake.requests
        assert follow_up.body["messages"][-1] == {
            "role": "user",
            "content": [_weather_result("Paris"), {"text": "And tomorrow?"}],
        }

    @pytest.mark.parametrize("edit", ["mask response", "move results", "repeat results", "rebuild as ordinary"])
    async def test_closed_round_keeps_visible_text_without_sending_orphan_results(
        self, tool_round_bedrock: ToolRoundTripBedrock, edit: str
    ) -> None:
        fake = tool_round_bedrock
        _script_tool_round(fake)
        stream = MemoryStream()
        agent = Agent("weather", config=fake.config(), tools=[get_weather])
        await agent.ask("Weather in Paris?", stream=stream)
        agent.add_policy(EditClosedRound(edit))

        await agent.ask("And tomorrow?", stream=stream)

        first, follow_up, new_turn = fake.requests
        prefix = follow_up.body["messages"] if edit == "repeat results" else first.body["messages"]
        assistant = [{"text": "Sunny."}]
        if edit != "repeat results":
            assistant.insert(0, {"text": "masked" if edit == "mask response" else "Let me check."})
        assert new_turn.body["messages"] == [
            *prefix,
            {"role": "assistant", "content": assistant},
            {"role": "user", "content": [{"text": "And tomorrow?"}]},
        ]

    @pytest.mark.parametrize(
        ("streaming", "model", "is_claude"),
        [
            pytest.param(False, "anthropic.claude-3-7-sonnet-20250219-v1:0", True, id="claude-id"),
            pytest.param(
                True,
                "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-3-7-sonnet-20250219-v1:0",
                True,
                id="claude-profile-arn",
            ),
            pytest.param(False, "m1", False, id="unknown-converse"),
            pytest.param(True, "m1", False, id="unknown-stream"),
        ],
    )
    async def test_only_known_claude_tool_rounds_require_reasoning_signatures(
        self, tool_round_bedrock: ToolRoundTripBedrock, streaming: bool, model: str, is_claude: bool
    ) -> None:
        fake = tool_round_bedrock
        _script_tool_round(fake, streaming=streaming)
        content = fake.response["output"]["message"]["content"]
        content[0]["reasoningContent"]["reasoningText"].pop("signature")
        if streaming:
            fake.stream_events = [
                (kind, frame)
                for kind, frame in fake.stream_events
                if "signature" not in frame.get("delta", {}).get("reasoningContent", {})
            ]
        agent = Agent("weather", config=fake.config(model=model, streaming=streaming), tools=[get_weather])

        if is_claude:
            with pytest.raises(ValueError, match="missing reasoning signature"):
                await agent.ask("Weather in Paris?")
            assert len(fake.requests) == 1
            return

        await agent.ask("Weather in Paris?")

        first, follow_up = fake.requests
        assert follow_up.body["messages"] == [
            *first.body["messages"],
            {"role": "assistant", "content": content},
            {"role": "user", "content": [_weather_result("Paris")]},
        ]

    @pytest.mark.parametrize(
        "missing_event", ["messageStop", "reasoning block stop", "first block", "reasoning deltas"]
    )
    async def test_incomplete_stream_never_sends_a_tool_follow_up(
        self, tool_round_bedrock: ToolRoundTripBedrock, missing_event: str
    ) -> None:
        fake = tool_round_bedrock
        _script_tool_round(fake, streaming=True)
        if missing_event == "messageStop":
            fake.stream_events = [(kind, frame) for kind, frame in fake.stream_events if kind != "messageStop"]
        elif missing_event == "reasoning deltas":
            # Both reasoning block stops remain, so the indexes still look contiguous.
            fake.stream_events = [
                (kind, frame) for kind, frame in fake.stream_events if "reasoningContent" not in frame.get("delta", {})
            ]
        else:
            fake.stream_events = [
                (kind, frame)
                for kind, frame in fake.stream_events
                if frame.get("contentBlockIndex") != 0
                or (missing_event == "reasoning block stop" and kind != "contentBlockStop")
            ]
        agent = Agent("weather", config=fake.config(streaming=True), tools=[get_weather])

        with pytest.raises(ValueError, match="Incomplete Bedrock ConverseStream response"):
            await agent.ask("Weather in Paris?")

        assert len(fake.requests) == 1

    @pytest.mark.parametrize("stop_reason", ["tool_use", "max_tokens"])
    async def test_inconsistent_converse_stop_reason_never_sends_a_tool_follow_up(
        self, tool_round_bedrock: ToolRoundTripBedrock, stop_reason: str
    ) -> None:
        fake = tool_round_bedrock
        content = [{"text": "Let me check."}] if stop_reason == "tool_use" else [_weather_call("Paris")]
        fake.response = make_converse_response(stop_reason=stop_reason, content=content)
        agent = Agent("weather", config=fake.config(), tools=[get_weather])

        with pytest.raises(ValueError, match="inconsistent tool calls and stopReason"):
            await agent.ask("Weather in Paris?")

        assert len(fake.requests) == 1

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_reasoning_answer_with_citation_keeps_only_visible_text_in_next_request(
        self, tool_round_bedrock: ToolRoundTripBedrock, streaming: bool
    ) -> None:
        fake = tool_round_bedrock
        fake.response = make_converse_response(
            content=[
                {"reasoningContent": {"reasoningText": {"text": "Check the forecast.", "signature": "sig"}}},
                {"text": "Sunny."},
                {"citationsContent": {"citations": [{"title": "Forecast"}]}},
            ],
        )
        fake.stream_events = [
            ("messageStart", {"role": "assistant"}),
            (
                "contentBlockDelta",
                {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "Check the forecast."}}},
            ),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": {"signature": "sig"}}}),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"text": "Sunny."}}),
            ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"citation": {"title": "Forecast"}}}),
            ("contentBlockStop", {"contentBlockIndex": 1}),
            ("messageStop", {"stopReason": "end_turn"}),
        ]
        agent = Agent("weather", config=fake.config(streaming=streaming))

        reply = await agent.ask("Weather in Paris?")
        assert reply.body == "Sunny."
        await reply.ask("And tomorrow?")

        _, follow_up = fake.requests
        assert follow_up.body["messages"] == [
            {"role": "user", "content": [{"text": "Weather in Paris?"}]},
            {"role": "assistant", "content": [{"text": "Sunny."}]},
            {"role": "user", "content": [{"text": "And tomorrow?"}]},
        ]

    async def test_signed_stream_cannot_replay_only_part_of_the_assistant_turn(
        self, tool_round_bedrock: ToolRoundTripBedrock
    ) -> None:
        fake = tool_round_bedrock
        _script_tool_round(fake, streaming=True)
        text_stop = fake.stream_events.index(("contentBlockStop", {"contentBlockIndex": 1}))
        fake.stream_events.insert(
            text_stop, ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"citation": {"title": "Forecast"}}})
        )
        agent = Agent("weather", config=fake.config(streaming=True), tools=[get_weather])

        with pytest.raises(ValueError, match="Unsupported Bedrock reasoning response content: citation"):
            await agent.ask("Weather in Paris?")

        assert len(fake.requests) == 1

    @pytest.mark.parametrize(
        ("malformation", "error"),
        [
            ("mixed text", "mixed content block"),
            ("mixed tool result", "mixed content block"),
            ("no message start", "missing messageStart"),
            ("no tool block stop", "missing contentBlockStop"),
            ("truncated tool input", "tool input: expected JSON"),
        ],
    )
    async def test_malformed_ordinary_stream_does_not_execute_tools(
        self, tool_round_bedrock: ToolRoundTripBedrock, malformation: str, error: str
    ) -> None:
        fake = tool_round_bedrock
        fake.stream_events = [
            ("messageStart", {"role": "assistant"}),
            (
                "contentBlockStart",
                {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "tu_1", "name": "get_weather"}}},
            ),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"toolUse": {"input": '{"city":"Paris"}'}}}),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            ("messageStop", {"stopReason": "tool_use"}),
        ]
        if malformation == "no message start":
            fake.stream_events.pop(0)
        elif malformation == "no tool block stop":
            fake.stream_events.pop(3)
        elif malformation == "truncated tool input":
            fake.stream_events[2][1]["delta"]["toolUse"]["input"] = '{"city":"Paris"'
        else:
            delta = {"text": "Oops."} if malformation == "mixed text" else {"toolResult": [{"text": "Oops."}]}
            fake.stream_events.insert(2, ("contentBlockDelta", {"contentBlockIndex": 0, "delta": delta}))
        agent = Agent("weather", config=fake.config(streaming=True), tools=[get_weather])
        stream = MemoryStream()
        events = recording(stream)

        with pytest.raises(ValueError, match=error):
            await agent.ask("Weather in Paris?", stream=stream)

        assert not any(isinstance(event, ToolCallEvent) for event in events)
        assert len(fake.requests) == 1

    @pytest.mark.parametrize(
        ("event_type", "block"),
        [
            ("contentBlockDelta", {"delta": {"citation": {"title": "Forecast"}}}),
            ("contentBlockStart", {"start": {"futureContent": {}}}),
        ],
    )
    async def test_ordinary_stream_still_ignores_unsupported_blocks_before_a_tool_call(
        self, tool_round_bedrock: ToolRoundTripBedrock, event_type: str, block: dict[str, Any]
    ) -> None:
        fake = tool_round_bedrock
        fake.stream_events = [
            ("messageStart", {"role": "assistant"}),
            (event_type, {"contentBlockIndex": 0, **block}),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            (
                "contentBlockStart",
                {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "tu_1", "name": "get_weather"}}},
            ),
            ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"city":"Paris"}'}}}),
            ("contentBlockStop", {"contentBlockIndex": 1}),
            ("messageStop", {"stopReason": "tool_use"}),
        ]
        agent = Agent("weather", config=fake.config(streaming=True), tools=[get_weather])

        await agent.ask("Weather in Paris?")

        _, follow_up = fake.requests
        assert follow_up.body["messages"][-2:] == [
            {"role": "assistant", "content": [_weather_call("Paris")]},
            {"role": "user", "content": [_weather_result("Paris")]},
        ]

    async def test_legacy_replay_keeps_visible_text_across_a_status_observation(self, bedrock: FakeBedrock) -> None:
        stream = MemoryStream()
        call = ToolCallEvent(id="tu_1", name="get_weather", arguments="{}")
        await stream.history.replace([
            ModelRequest([TextInput("Weather in Paris?")]),
            BedrockReasoningEvent.from_dict({"blocks": [{"reasoningText": {"text": "private"}}]}),
            StatusObservation([TextInput("Checking")], source="test"),
            ModelResponse(message=ModelMessage("Sunny."), tool_calls=ToolCallsEvent([call])),
            ToolResultsEvent([ToolResultEvent.from_call(call, "Paris")]),
        ])
        await Agent("weather", config=bedrock.config()).ask("And tomorrow?", stream=stream)

        assert bedrock.body["messages"] == [
            {"role": "user", "content": [{"text": "Weather in Paris?"}, {"text": "Checking"}]},
            {"role": "assistant", "content": [{"text": "Sunny."}]},
            {"role": "user", "content": [{"text": "And tomorrow?"}]},
        ]
