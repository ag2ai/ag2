# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Any

import pytest
from fast_depends.pydantic import PydanticSerializer

from ag2.events import ToolCallEvent, ToolResult, ToolResultEvent
from ag2.extensions.nlip.mappers import build_request_message, parse_request_message
from ag2.types import SendableMessage

_SERIALIZER = PydanticSerializer(pydantic_config={"arbitrary_types_allowed": True}, use_fastdepends_errors=False)


class IndentedSerializer(PydanticSerializer):
    """Pretty-printed JSON, so its output differs from the default compact JSON."""

    @staticmethod
    def encode(message: Any) -> bytes:
        return json.dumps(message, indent=2).encode()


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
    # A tool returning a ``dict`` yields a ``DataInput`` part. The NLIP payload
    # carries text only, so it must be what the serializer encodes, as a
    # provider mapper sends it, not ``str(part)`` ("DataInput(data={...})").
    call = ToolCallEvent(id="call-1", name="get_weather", arguments="{}")
    sent = ToolResultEvent.from_call(call, ToolResult(returned))

    message = build_request_message("hi", serializer=_SERIALIZER, history_events=[sent], tool_results=[sent])
    parsed = parse_request_message(message)
    [from_tool_results] = parsed.tool_results
    [from_history] = parsed.history_events

    received = ToolResultEvent(parent_id="call-1", name="get_weather", result=ToolResult(expected))
    assert from_tool_results == received
    assert from_history == received


def test_tool_results_are_encoded_with_the_supplied_serializer() -> None:
    call = ToolCallEvent(id="call-1", name="get_weather", arguments="{}")
    sent = ToolResultEvent.from_call(call, {"city": "Paris", "temp_c": 21})

    message = build_request_message("hi", serializer=IndentedSerializer(), history_events=[sent], tool_results=[sent])
    parsed = parse_request_message(message)

    received = ToolResultEvent.from_call(call, '{\n  "city": "Paris",\n  "temp_c": 21\n}')
    assert parsed.tool_results == [received]  # the ``ag2_tool_results`` submessage
    assert parsed.history_events == [received]  # the ``ag2_chat_history`` submessage
