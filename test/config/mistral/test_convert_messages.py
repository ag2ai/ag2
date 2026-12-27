# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from fast_depends.library.serializer import SerializerProto
from mistralai.client.models import (
    AssistantMessage,
    DocumentURLChunk,
    FileChunk,
    FunctionCall,
    ImageURL,
    ImageURLChunk,
    SystemMessage,
    TextChunk,
    ToolCall,
    ToolMessage,
    UserMessage,
)

from ag2 import ToolResult
from ag2.compact import CompactionSummary
from ag2.config.mistral.mappers import convert_messages
from ag2.events import (
    AudioInput,
    BaseEvent,
    BinaryInput,
    BinaryType,
    DataInput,
    DocumentInput,
    FileIdInput,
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
    UrlInput,
)
from ag2.exceptions import UnsupportedInputError


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        (["You are helpful.", "", "Be brief."], [SystemMessage(content="You are helpful.\nBe brief.")]),
        (["", ""], []),
    ],
)
def test_only_nonempty_system_prompts_are_joined(
    serializer: SerializerProto, prompt: list[str], expected: list[SystemMessage]
) -> None:
    assert convert_messages(prompt, [], serializer) == expected


@pytest.mark.parametrize(
    ("part", "expected"),
    [
        pytest.param(TextInput("hello"), UserMessage(content="hello"), id="single-text"),
        pytest.param(
            ImageInput(url="https://example.com/cat.png"),
            UserMessage(content=[ImageURLChunk(image_url="https://example.com/cat.png")]),
            id="image-url",
        ),
        pytest.param(
            UrlInput("https://example.com/cat.png", kind=BinaryType.IMAGE, metadata={"detail": "low"}),
            UserMessage(content=[ImageURLChunk(image_url=ImageURL(url="https://example.com/cat.png", detail="low"))]),
            id="image-url-detail",
        ),
        pytest.param(
            ImageInput(data=b"\x89PNG\r\n\x1a\n", media_type="image/png"),
            UserMessage(content=[ImageURLChunk(image_url="data:image/png;base64,iVBORw0KGgo=")]),
            id="image-data",
        ),
        pytest.param(
            BinaryInput(b"png", kind=BinaryType.IMAGE, media_type="image/png", vendor_metadata={"detail": "high"}),
            UserMessage(content=[ImageURLChunk(image_url=ImageURL(url="data:image/png;base64,cG5n", detail="high"))]),
            id="image-data-detail",
        ),
        pytest.param(
            DocumentInput(url="https://example.com/report.pdf"),
            UserMessage(content=[DocumentURLChunk(document_url="https://example.com/report.pdf", document_name=None)]),
            id="document-url",
        ),
        pytest.param(
            DocumentInput(data=b"%PDF-", media_type="application/pdf"),
            UserMessage(
                content=[DocumentURLChunk(document_url="data:application/pdf;base64,JVBERi0=", document_name=None)]
            ),
            id="document-data",
        ),
        pytest.param(
            FileIdInput(file_id="file_123"), UserMessage(content=[FileChunk(file_id="file_123")]), id="file-id"
        ),
    ],
)
def test_user_content(serializer: SerializerProto, part: Input, expected: UserMessage) -> None:
    assert convert_messages([], [ModelRequest([part])], serializer) == [expected]


def test_data_input_is_serialized_as_text(serializer: SerializerProto) -> None:
    data = DataInput({"category": "books", "limit": 3})

    result = convert_messages([], [ModelRequest([data])], serializer)

    assert result == [UserMessage(content=serializer.encode(data.data).decode())]


def test_multiple_parts_stay_as_chunks(serializer: SerializerProto) -> None:
    request = ModelRequest([TextInput("look:"), TextInput("here")])

    assert convert_messages([], [request], serializer) == [
        UserMessage(content=[TextChunk(text="look:"), TextChunk(text="here")])
    ]


def test_document_from_path_carries_filename(serializer: SerializerProto, tmp_path: Path) -> None:
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-")
    request = ModelRequest([DocumentInput(path=pdf)])

    assert convert_messages([], [request], serializer) == [
        UserMessage(
            content=[DocumentURLChunk(document_url="data:application/pdf;base64,JVBERi0=", document_name="report.pdf")]
        )
    ]


@pytest.mark.parametrize(
    "part",
    [AudioInput(data=b"\x00", media_type="audio/wav"), AudioInput(url="https://example.com/audio.wav"), Input()],
    ids=["audio-bytes", "audio-url", "unknown-input"],
)
def test_unsupported_input(serializer: SerializerProto, part: Input) -> None:
    with pytest.raises(UnsupportedInputError, match="mistral"):
        convert_messages([], [ModelRequest([part])], serializer)


def test_compaction_summary_becomes_user_turn(serializer: SerializerProto) -> None:
    summary = CompactionSummary(summary="we discussed books", event_count=4)

    assert convert_messages([], [summary], serializer) == [
        UserMessage(content="[Summary of earlier conversation]\nwe discussed books")
    ]


def test_assistant_text_with_and_without_tool_calls(serializer: SerializerProto) -> None:
    response = ModelResponse(
        message=ModelMessage("Let me check."),
        tool_calls=ToolCallsEvent([ToolCallEvent(id="tc_1", name="list_items", arguments='{"category": "books"}')]),
    )
    done = ModelResponse(message=ModelMessage("done"))

    assert convert_messages([], [response, done], serializer) == [
        AssistantMessage(
            content="Let me check.",
            tool_calls=[
                ToolCall(id="tc_1", function=FunctionCall(name="list_items", arguments='{"category": "books"}'))
            ],
        ),
        AssistantMessage(content="done", tool_calls=None),
    ]


def test_tool_results_and_errors_are_sent_only_once(serializer: SerializerProto) -> None:
    success = ToolResultEvent(parent_id="tc_1", name="list_items", result=ToolResult("42"))
    error = ToolErrorEvent(parent_id="tc_2", name="fail", error=ValueError("boom"), result=ToolResult("boom"))
    history = [ToolResultsEvent([success, error]), success, error]

    assert convert_messages([], history, serializer) == [
        ToolMessage(content="42", tool_call_id="tc_1"),
        ToolMessage(content="boom", tool_call_id="tc_2"),
    ]


def test_final_tool_history_replays_each_result_once(
    final_turn_history: list[BaseEvent], serializer: SerializerProto
) -> None:
    assert convert_messages([], final_turn_history, serializer) == [
        UserMessage(content="first turn"),
        AssistantMessage(
            content=None,
            tool_calls=[
                ToolCall(id="final-call", function=FunctionCall(name="finish", arguments="{}"), index=0),
                ToolCall(id="lookup-call", function=FunctionCall(name="lookup", arguments="{}"), index=0),
            ],
        ),
        ToolMessage(content="sent", tool_call_id="final-call"),
        ToolMessage(content="lookup result", tool_call_id="lookup-call"),
        AssistantMessage(content="sent", tool_calls=None),
        UserMessage(content="second turn"),
        AssistantMessage(content="second reply", tool_calls=None),
    ]
