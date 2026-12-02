# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2.events import ToolCallEvent, ToolResult, ToolResultEvent
from ag2.extensions.nlip.mappers import build_request_message, parse_request_message
from ag2.types import SendableMessage


@pytest.mark.parametrize(
    ("returned", "expected"),
    [
        pytest.param({"city": "Paris", "temp_c": 21}, '{"city":"Paris","temp_c":21}', id="dict"),
        pytest.param([1, "two"], '[1,"two"]', id="list"),
        pytest.param(42, "42", id="int"),
        pytest.param(b"\xff", "b'\\xff'", id="no-json-form"),
        pytest.param("21 C", "21 C", id="plain-text"),
    ],
)
def test_structured_tool_result_round_trips_as_json(returned: SendableMessage, expected: str) -> None:
    # A tool returning a ``dict`` yields a ``DataInput`` part. The NLIP payload
    # carries text only, so it must be the JSON a provider mapper would send,
    # not ``str(part)`` ("DataInput(data={...})").
    call = ToolCallEvent(id="call-1", name="get_weather", arguments="{}")
    sent = ToolResultEvent.from_call(call, ToolResult(returned))

    message = build_request_message("hi", history_events=[sent], tool_results=[sent])
    parsed = parse_request_message(message)
    [from_tool_results] = parsed.tool_results
    [from_history] = parsed.history_events

    received = ToolResultEvent(parent_id="call-1", name="get_weather", result=ToolResult(expected))
    assert from_tool_results == received
    assert from_history == received
