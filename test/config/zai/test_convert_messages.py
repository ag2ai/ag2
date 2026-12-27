# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from fast_depends.library.serializer import SerializerProto

from ag2 import ToolResult
from ag2.compact import CompactionSummary
from ag2.config.zai.mappers import convert_messages
from ag2.events import (
    BaseEvent,
    DataInput,
    ImageInput,
    Input,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.exceptions import UnsupportedInputError
from ag2.types import SendableTable


def test_system_prompt_and_text(serializer: SerializerProto) -> None:
    result = convert_messages(["You are helpful.", "Be brief."], [ModelRequest([TextInput("hello")])], serializer)

    assert result == [
        {"role": "system", "content": "You are helpful.\nBe brief."},
        {"role": "user", "content": "hello"},
    ]


def test_data_input_serialization(serializer: SerializerProto) -> None:
    data: SendableTable = {"category": "books", "limit": 3}
    result = convert_messages([], [ModelRequest([DataInput(data)])], serializer)

    assert result == [{"role": "user", "content": serializer.encode(data).decode()}]


def test_multipart_user_and_tool_content(serializer: SerializerProto) -> None:
    parts: list[Input] = [TextInput("Here:"), DataInput([1, 2])]
    result = convert_messages(
        [],
        [
            ModelRequest(parts),
            ToolResultEvent(parent_id="tc_1", name="list_items", result=ToolResult(parts=parts)),
        ],
        serializer,
    )

    content = [{"type": "text", "text": "Here:"}, {"type": "text", "text": serializer.encode([1, 2]).decode()}]
    assert result == [
        {"role": "user", "content": content},
        {"role": "tool", "tool_call_id": "tc_1", "content": content},
    ]


def test_assistant_text_and_tool_call(serializer: SerializerProto) -> None:
    response = ModelResponse(
        message=ModelMessage("Let me check."),
        tool_calls=ToolCallsEvent([ToolCallEvent(id="tc_1", name="list_items", arguments='{"category": "books"}')]),
    )

    assert convert_messages([], [response], serializer) == [
        {
            "role": "assistant",
            "content": "Let me check.",
            "tool_calls": [
                {
                    "id": "tc_1",
                    "type": "function",
                    "function": {"name": "list_items", "arguments": '{"category": "books"}'},
                }
            ],
        }
    ]


def test_assistant_without_message_has_explicit_null_content(serializer: SerializerProto) -> None:
    assert convert_messages([], [ModelResponse()], serializer) == [{"role": "assistant", "content": None}]


@pytest.mark.parametrize("history", ["loose", "wrapped", "both"])
def test_tool_result_and_error_replay_once(history: str, serializer: SerializerProto) -> None:
    results = [
        ToolResultEvent(parent_id="tc_1", name="list_items", result=ToolResult("apple")),
        ToolErrorEvent(parent_id="tc_2", name="fail", error=ValueError("boom"), result=ToolResult("boom")),
    ]
    events: list[BaseEvent] = []
    if history != "wrapped":
        events.extend(results)
    if history != "loose":
        events.append(ToolResultsEvent(results))

    assert convert_messages([], events, serializer) == [
        {"role": "tool", "tool_call_id": "tc_1", "content": "apple"},
        {"role": "tool", "tool_call_id": "tc_2", "content": "boom"},
    ]


def test_final_tool_history_replays_each_result_once(
    final_turn_history: list[BaseEvent], serializer: SerializerProto
) -> None:
    """A ``final=True`` turn replays both results of its batch exactly once."""
    assert convert_messages([], iter(final_turn_history), serializer) == [
        {"role": "user", "content": "first turn"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "final-call", "type": "function", "function": {"name": "finish", "arguments": "{}"}},
                {"id": "lookup-call", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "final-call", "content": "sent"},
        {"role": "tool", "tool_call_id": "lookup-call", "content": "lookup result"},
        {"role": "assistant", "content": "sent"},
        {"role": "user", "content": "second turn"},
        {"role": "assistant", "content": "second reply"},
    ]


def test_compaction_summary(serializer: SerializerProto) -> None:
    result = convert_messages([], [CompactionSummary(summary="Looked up Paris.", event_count=3)], serializer)

    assert result == [{"role": "user", "content": "[Summary of earlier conversation]\nLooked up Paris."}]


@pytest.mark.parametrize(
    "part",
    [
        ImageInput("https://example.test/image.png"),
        ImageInput(data=b"image", media_type="image/png"),
        ImageInput(file_id="f"),
    ],
    ids=["url", "binary", "file-id"],
)
def test_unsupported_input_raises(part: Input, serializer: SerializerProto) -> None:
    with pytest.raises(UnsupportedInputError, match=f"`{type(part).__name__}`.*`zai`"):
        convert_messages([], [ModelRequest([part])], serializer)
