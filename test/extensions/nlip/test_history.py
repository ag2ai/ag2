# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from nlip_sdk.nlip import NLIP_Factory, NLIP_Message

from ag2.events import (
    ModelMessage,
    ModelMessageChunk,
    ModelRequest,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolResult,
    ToolResultEvent,
)
from ag2.extensions.nlip.errors import RehydratedNlipToolError
from ag2.extensions.nlip.mappers import ParsedNlipRequest, build_request_message, parse_request_message


class TestNlipHistory:
    def test_tool_history_preserves_order_ids_and_errors_but_not_streamed_chunks(self) -> None:
        first = ToolCallEvent(name="lookup", arguments='{"item": "coat"}')
        second = ToolCallEvent(name="lookup", arguments='{"item": "hat"}')
        calls = ToolCallsEvent([first, second])
        success = ToolResultEvent.from_call(first, "blue")
        failure = ToolErrorEvent.from_call(second, LookupError("missing"))
        message = build_request_message(
            "Try again",
            history_events=[calls, first, second, success, failure, ModelMessageChunk("On"), ModelMessage("One found")],
        )

        parsed = parse_request_message(NLIP_Message.model_validate_json(message.to_json()))

        assert parsed == ParsedNlipRequest(
            text="Try again",
            history_events=[
                calls,
                first,
                second,
                success,
                ToolErrorEvent(
                    name=second.name,
                    parent_id=second.id,
                    error=RehydratedNlipToolError("missing"),
                    result=failure.result,
                ),
                ModelMessage("One found"),
            ],
        )
        _, _, _, result, error, _ = parsed.history_events
        assert type(result) is ToolResultEvent
        assert type(error) is ToolErrorEvent
        # ToolErrorEvent equality compares the exception, not the content shown to the model.
        assert error.result == failure.result

    def test_unrecognized_entries_do_not_discard_valid_history_or_tool_results(self) -> None:
        message = NLIP_Factory.create_text("")
        message.add_json(
            {"events": [None, {"kind": "future_event"}, {"kind": "user_input", "parts": [{"text": "lookup"}]}]},
            label="ag2_chat_history",
        )
        message.add_json(
            {"results": [None, {"parent_id": "call-2", "name": "lookup", "content": "blue"}]},
            label="ag2_tool_results",
        )

        assert parse_request_message(message) == ParsedNlipRequest(
            history_events=[ModelRequest([TextInput("lookup")])],
            tool_results=[ToolResultEvent(name="lookup", parent_id="call-2", result=ToolResult("blue"))],
        )
