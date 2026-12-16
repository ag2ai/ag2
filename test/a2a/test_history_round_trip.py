# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from fast_depends.pydantic import PydanticSerializer

from ag2 import Agent
from ag2.a2a.mappers import build_tool_result_message, events_to_payload, parse_message, payload_to_events
from ag2.events import (
    ClientToolHandoff,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolResult,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.testing import TestConfig, TrackingConfig
from ag2.types import SendableMessage

from .test_e2e_client_tools import IndentedSerializer

_SERIALIZER = PydanticSerializer(pydantic_config={"arbitrary_types_allowed": True}, use_fastdepends_errors=False)


@pytest.mark.asyncio
async def test_mixed_tool_batch_resumes_after_history_round_trip() -> None:
    local = ToolCallEvent(name="local")
    remote = ToolCallEvent(name="remote")
    response = ModelResponse(tool_calls=ToolCallsEvent([local, remote]))
    local_result = ToolResultsEvent([ToolResultEvent.from_call(local, "amber")])
    remote_result = ToolResultEvent.from_call(remote, "indigo")
    handoff = ClientToolHandoff(tool_calls=ToolCallsEvent([remote]), response_force=True)
    request = ModelRequest([TextInput("Call both tools")])
    parsed = parse_message(
        build_tool_result_message(
            [remote_result],
            serializer=_SERIALIZER,
            task_id="task-1",
            history_events=[request, response, local_result, handoff],
        )
    )
    model = TrackingConfig(TestConfig("Done."))

    await Agent("server", config=model).resume(*parsed.history_events, ToolResultsEvent(parsed.tool_results))

    [call] = model.calls
    assert call.messages == (request, response, local_result, ToolResultsEvent([remote_result]))


def test_tool_calls_event_wrapper_round_trips() -> None:
    original = ToolCallsEvent([
        ToolCallEvent(id="call-1", name="get_local_time", arguments="{}"),
        ToolCallEvent(id="call-2", name="save_local_note", arguments='{"title":"x","body":"y"}'),
    ])

    [restored] = payload_to_events(events_to_payload([original], _SERIALIZER))

    assert restored == original


def test_tool_results_event_wrapper_round_trips() -> None:
    original = ToolResultsEvent([
        ToolResultEvent(parent_id="call-1", name="get_local_time", result=ToolResult("2026-05-09T16:00:00")),
        ToolResultEvent(parent_id="call-2", name="save_local_note", result=ToolResult("Saved.")),
    ])

    [restored] = payload_to_events(events_to_payload([original], _SERIALIZER))

    assert restored == original


def test_wrapper_and_leaves_serialize_independently() -> None:
    # If the wrapper gets dropped on the wire the Anthropic mapper falls
    # back to per-leaf handling, which then accesses ``message.content`` —
    # an attribute ToolResultEvent does not have — and crashes.
    leaf = ToolResultEvent(parent_id="call-1", name="t", result=ToolResult("ok"))
    wrapper = ToolResultsEvent([leaf])

    restored = payload_to_events(events_to_payload([wrapper, leaf], _SERIALIZER))

    assert restored == [wrapper, leaf]


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(TimeoutError(), id="empty-timeout"),
        pytest.param(AssertionError(), id="empty-assertion"),
        pytest.param(ValueError("out of range"), id="nonempty-value-error"),
    ],
)
def test_tool_error_round_trip_preserves_error_and_message(error: Exception) -> None:
    # ``str(TimeoutError())`` is ``""``; it must still come back as an error,
    # or the model receives the failure as a successful tool result.
    call = ToolCallEvent(id="call-1", name="get_weather", arguments="{}")
    sent = ToolErrorEvent.from_call(call, error)

    message = build_tool_result_message([sent], serializer=_SERIALIZER, history_events=[sent], task_id="task-1")
    parsed = parse_message(message)
    [from_tool_results] = parsed.tool_results
    [from_history] = parsed.history_events

    for restored in (from_tool_results, from_history):
        assert isinstance(restored, ToolErrorEvent)
        assert restored.parent_id == "call-1"
        assert restored.name == "get_weather"
        assert str(restored.error) == str(error)


@pytest.mark.parametrize(
    ("returned", "expected"),
    [
        pytest.param({"city": "Paris", "temp_c": 21}, '{"city":"Paris","temp_c":21}', id="dict"),
        pytest.param([1, "two"], '[1,"two"]', id="list"),
        pytest.param(42, "42", id="int"),
        pytest.param("21 C", "21 C", id="plain-text"),
    ],
)
def test_structured_tool_result_round_trips_as_json(returned: SendableMessage, expected: str) -> None:
    # A tool returning a ``dict`` yields a ``DataInput`` part. The wire carries text
    # only, so it must be what the serializer encodes, as a provider mapper sends
    # it, not ``str(part)`` ("DataInput(data={...})").
    call = ToolCallEvent(id="call-1", name="get_weather", arguments="{}")
    sent = ToolResultEvent.from_call(call, ToolResult(returned))

    message = build_tool_result_message([sent], serializer=_SERIALIZER, history_events=[sent], task_id="task-1")
    parsed = parse_message(message)
    [from_tool_results] = parsed.tool_results
    [from_history] = parsed.history_events

    received = ToolResultEvent(parent_id="call-1", name="get_weather", result=ToolResult(expected))
    assert from_tool_results == received
    assert from_history == received


def test_tool_results_are_encoded_with_the_supplied_serializer() -> None:
    call = ToolCallEvent(id="call-1", name="get_weather", arguments="{}")
    sent = ToolResultEvent.from_call(call, ToolResult({"city": "Paris", "temp_c": 21}))

    message = build_tool_result_message(
        [sent], serializer=IndentedSerializer(), history_events=[sent], task_id="task-1"
    )
    parsed = parse_message(message)

    received = ToolResultEvent(
        parent_id="call-1", name="get_weather", result=ToolResult('{\n  "city": "Paris",\n  "temp_c": 21\n}')
    )
    assert parsed.tool_results == [received]  # the ``tool-result+json`` Part
    assert parsed.history_events == [received]  # the ``ag2.history+json`` history
