# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from fast_depends.use import SerializerCls

from ag2.config.zai.mappers import convert_messages
from ag2.events import ModelResponse, ToolCallEvent, ToolCallsEvent, ToolResultEvent, ToolResultsEvent


def test_nested_results_are_not_standalone_provider_messages() -> None:
    report = ToolCallEvent("report", id="report-id")
    child = ToolCallEvent("lookup", outer_call_id=report.id)
    row = ToolResultEvent.from_call(child, "private-row")
    outer = ToolResultEvent.from_call(report, "11")

    assert SerializerCls is not None
    wrapped = [ModelResponse(tool_calls=ToolCallsEvent([child])), ToolResultsEvent([row])]
    assert convert_messages([], wrapped, SerializerCls) == []
    assert convert_messages([], [child, row, ToolResultsEvent([outer])], SerializerCls) == [
        {"role": "tool", "tool_call_id": "report-id", "content": "11"},
    ]
