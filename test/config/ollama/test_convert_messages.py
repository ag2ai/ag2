# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from fast_depends.library.serializer import SerializerProto
from ollama import Message

from ag2.compact import CompactionSummary
from ag2.config.ollama.mappers import convert_messages
from ag2.events import (
    AudioInput,
    BaseEvent,
    BinaryInput,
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
    ToolResult,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.exceptions import UnsupportedInputError


class TestReplayToolArguments:
    @pytest.mark.parametrize("arguments", ["", None, '{"category": ', "[]", "null"])
    def test_missing_or_invalid_arguments_replay_as_empty_dict(
        self, serializer: SerializerProto, arguments: str | None
    ) -> None:
        # Stored histories may contain null even though new calls require a string.
        call = ToolCallEvent.from_dict({"id": "tc_1", "name": "list_items", "arguments": arguments})
        response = ModelResponse(tool_calls=ToolCallsEvent([call]))

        assert convert_messages([], [response], serializer) == [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "list_items", "arguments": {}}}],
            }
        ]

    def test_valid_arguments_and_assistant_text_are_preserved(self, serializer: SerializerProto) -> None:
        call = ToolCallEvent(name="list_items", arguments='{"category": "books"}')
        response = ModelResponse(ModelMessage("Looking up books"), tool_calls=ToolCallsEvent([call]))

        assert convert_messages([], [response], serializer) == [
            {
                "role": "assistant",
                "content": "Looking up books",
                "tool_calls": [{"function": {"name": "list_items", "arguments": {"category": "books"}}}],
            }
        ]


@pytest.mark.parametrize(
    "part",
    [
        pytest.param(AudioInput(url="https://example.com/audio.wav"), id="audio-url"),
        pytest.param(ImageInput(url="https://example.com/img.png"), id="image-url"),
        pytest.param(DocumentInput(url="https://example.com/doc.pdf"), id="document-url"),
        pytest.param(FileIdInput(file_id="file-abc123"), id="file-id"),
        pytest.param(BinaryInput(data=b"data", media_type="image/png"), id="unclassified-binary"),
        pytest.param(DocumentInput(data=b"pdf", media_type="application/pdf"), id="binary-document"),
    ],
)
def test_unsupported_user_input(serializer: SerializerProto, part: Input) -> None:
    with pytest.raises(UnsupportedInputError, match=f"{type(part).__name__}.*ollama"):
        convert_messages([], [ModelRequest([part])], serializer)


class TestImageBinaryInput:
    @pytest.mark.parametrize(
        ("images", "encoded"),
        [([b"\x89PNG\r\n"], ["iVBORw0K"]), ([b"\x89PNG\r\n", b"\x89PNG\r\nB"], ["iVBORw0K", "iVBORw0KQg=="])],
    )
    def test_images_without_text(self, serializer: SerializerProto, images: list[bytes], encoded: list[str]) -> None:
        request = ModelRequest([ImageInput(data=image, media_type="image/png") for image in images])

        assert convert_messages([], [request], serializer) == [{"role": "user", "content": "", "images": encoded}]

    @pytest.mark.parametrize("intro", [[], ["intro"]])
    def test_image_attaches_only_to_last_text(self, serializer: SerializerProto, intro: list[str]) -> None:
        request = ModelRequest([
            *(TextInput(text) for text in intro),
            TextInput("look at this"),
            ImageInput(data=b"\x89PNG\r\n", media_type="image/png"),
        ])

        assert convert_messages([], [request], serializer) == [
            *({"role": "user", "content": text} for text in intro),
            {"role": "user", "content": "look at this", "images": ["iVBORw0K"]},
        ]


def test_system_prompts_text_and_data_are_separate_messages(serializer: SerializerProto) -> None:
    request = ModelRequest([TextInput("first"), TextInput("second"), DataInput({"count": 2}), TextInput("third")])

    assert convert_messages(["Be brief.", "Use JSON."], [request], serializer) == [
        {"role": "system", "content": "Be brief."},
        {"role": "system", "content": "Use JSON."},
        {"role": "user", "content": "first"},
        {"role": "user", "content": "second"},
        {"role": "user", "content": '{"count":2}'},
        {"role": "user", "content": "third"},
    ]


def test_compaction_summary_renders_as_user_turn(serializer: SerializerProto) -> None:
    summary = CompactionSummary(summary="Looked up Paris and Tokyo.", event_count=6)

    assert convert_messages([], [summary], serializer) == [
        {"role": "user", "content": "[Summary of earlier conversation]\nLooked up Paris and Tokyo."}
    ]


@pytest.mark.parametrize(
    ("tool_result", "contents"),
    [
        pytest.param(ToolResult("first", "second"), ["first", "second"], id="multiple-text-parts"),
        pytest.param(ToolResult("items", DataInput({"count": 2})), ["items", '{"count":2}'], id="mixed-text-data"),
        pytest.param(ToolResult(), [""], id="empty-result"),
        pytest.param(ToolResult("unchanged\n"), ["unchanged\n"], id="single-text"),
        pytest.param(ToolResult(DataInput({"count": 2})), ['{"count":2}'], id="single-data"),
    ],
)
def test_tool_result_parts_stay_separate_valid_ollama_messages(
    serializer: SerializerProto, tool_result: ToolResult, contents: list[str]
) -> None:
    event = ToolResultsEvent([ToolResultEvent(parent_id="tc_1", name="lookup", result=tool_result)])

    messages = convert_messages([], [event], serializer)

    assert messages == [{"role": "tool", "tool_name": "lookup", "content": content} for content in contents]
    assert [Message.model_validate(m) for m in messages] == [
        Message(role="tool", tool_name="lookup", content=content) for content in contents
    ]


def test_images_are_not_supported_in_tool_results(serializer: SerializerProto) -> None:
    result = ToolResult(ImageInput(data=b"png", media_type="image/png"))
    event = ToolResultsEvent([ToolResultEvent(parent_id="tc_1", name="lookup", result=result)])

    with pytest.raises(UnsupportedInputError, match="BinaryInput.*ollama"):
        convert_messages([], [event], serializer)


def test_final_tool_history_replays_each_result_once(
    serializer: SerializerProto, final_turn_history: list[BaseEvent]
) -> None:
    assert convert_messages([], final_turn_history, serializer) == [
        {"role": "user", "content": "first turn"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "finish", "arguments": {}}},
                {"function": {"name": "lookup", "arguments": {}}},
            ],
        },
        {"role": "tool", "tool_name": "finish", "content": "sent"},
        {"role": "tool", "tool_name": "lookup", "content": "lookup result"},
        {"role": "assistant", "content": "sent"},
        {"role": "user", "content": "second turn"},
        {"role": "assistant", "content": "second reply"},
    ]
