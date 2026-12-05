# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import base64

import pytest
from dirty_equals import IsPartialDict
from fast_depends.use import SerializerCls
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
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolNotFoundEvent,
    ToolResult,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.exceptions import ToolNotFoundError, UnsupportedInputError


def _model_response_with_tool_call(arguments: str | None) -> ModelResponse:
    return ModelResponse(
        message=None,
        tool_calls=ToolCallsEvent(
            calls=[ToolCallEvent(id="tc_1", name="list_items", arguments=arguments)],
        ),
    )


class TestConvertMessagesEmptyArguments:
    """json.loads must not crash on empty or None tool call arguments."""

    @pytest.mark.parametrize("arguments", ["", None])
    def test_empty_arguments_produce_empty_dict(self, arguments: str | None) -> None:
        result = convert_messages([], [_model_response_with_tool_call(arguments)], SerializerCls)

        assert result[0] == IsPartialDict({
            "role": "assistant",
            "tool_calls": [IsPartialDict({"function": IsPartialDict({"name": "list_items", "arguments": {}})})],
        })

    def test_valid_arguments_are_preserved(self) -> None:
        result = convert_messages([], [_model_response_with_tool_call('{"category": "books"}')], SerializerCls)

        assert result[0] == IsPartialDict({
            "tool_calls": [IsPartialDict({"function": IsPartialDict({"arguments": {"category": "books"}})})],
        })

    def test_malformed_json_arguments_produce_empty_dict(self) -> None:
        """A tool call with malformed JSON must still replay: the execution
        side already turned it into a ToolErrorEvent, so re-parsing here
        must not brick the conversation."""
        result = convert_messages([], [_model_response_with_tool_call('{"category": ')], SerializerCls)

        assert result[0] == IsPartialDict({
            "role": "assistant",
            "tool_calls": [IsPartialDict({"function": IsPartialDict({"name": "list_items", "arguments": {}})})],
        })


def test_audio_url_input_raises() -> None:
    with pytest.raises(UnsupportedInputError, match="UrlInput.*ollama"):
        convert_messages([], [ModelRequest([AudioInput(url="https://example.com/audio.wav")])], SerializerCls)


def test_image_input_raises() -> None:
    with pytest.raises(UnsupportedInputError, match="UrlInput.*ollama"):
        convert_messages([], [ModelRequest([ImageInput(url="https://example.com/img.png")])], SerializerCls)


def test_document_url_input_raises() -> None:
    with pytest.raises(UnsupportedInputError, match="UrlInput.*ollama"):
        convert_messages([], [ModelRequest([DocumentInput(url="https://example.com/doc.pdf")])], SerializerCls)


def test_file_id_input_raises() -> None:
    with pytest.raises(UnsupportedInputError, match="FileIdInput.*ollama"):
        convert_messages([], [ModelRequest([FileIdInput(file_id="file-abc123")])], SerializerCls)


def test_binary_input_raises() -> None:
    with pytest.raises(UnsupportedInputError, match="BinaryInput.*ollama"):
        convert_messages([], [ModelRequest([BinaryInput(data=b"data", media_type="image/png")])], SerializerCls)


class TestImageBinaryInput:
    """Ollama multimodal (llava) — images travel via the `images` field on the user message."""

    PNG = b"\x89PNG\r\n"

    def test_image_only(self) -> None:
        result = convert_messages(
            [], [ModelRequest([ImageInput(data=self.PNG, media_type="image/png")])], SerializerCls
        )

        b64 = base64.b64encode(self.PNG).decode()
        assert result == [{"role": "user", "content": "", "images": [b64]}]

    def test_text_plus_image(self) -> None:
        result = convert_messages(
            [],
            [ModelRequest([TextInput("what is in this image?"), ImageInput(data=self.PNG, media_type="image/png")])],
            SerializerCls,
        )

        b64 = base64.b64encode(self.PNG).decode()
        assert result == [
            {"role": "user", "content": "what is in this image?", "images": [b64]},
        ]

    def test_multiple_images(self) -> None:
        png2 = b"\x89PNG\r\nB"
        result = convert_messages(
            [],
            [
                ModelRequest([
                    ImageInput(data=self.PNG, media_type="image/png"),
                    ImageInput(data=png2, media_type="image/png"),
                ])
            ],
            SerializerCls,
        )

        assert result == [
            {
                "role": "user",
                "content": "",
                "images": [base64.b64encode(self.PNG).decode(), base64.b64encode(png2).decode()],
            }
        ]

    def test_text_without_image_stays_plain(self) -> None:
        """Regression: text-only message must not acquire an `images` key."""
        result = convert_messages([], [ModelRequest([TextInput("hello")])], SerializerCls)

        assert result == [{"role": "user", "content": "hello"}]


def test_multiple_text_inputs_emit_separate_messages() -> None:
    """Multiple TextInput in one turn must not be joined; emit one user message each."""
    result = convert_messages(
        [], [ModelRequest([TextInput("first"), TextInput("second"), TextInput("third")])], SerializerCls
    )

    assert result == [
        {"role": "user", "content": "first"},
        {"role": "user", "content": "second"},
        {"role": "user", "content": "third"},
    ]


def test_multiple_text_inputs_with_images_attach_to_last() -> None:
    """Images must attach to the last TextInput to stay within the same turn."""
    png = b"\x89PNG\r\n"
    result = convert_messages(
        [],
        [ModelRequest([TextInput("intro"), TextInput("look at this"), ImageInput(data=png, media_type="image/png")])],
        SerializerCls,
    )

    b64 = base64.b64encode(png).decode()
    assert result == [
        {"role": "user", "content": "intro"},
        {"role": "user", "content": "look at this", "images": [b64]},
    ]


def test_hallucinated_tool_call_maps_with_error_text() -> None:
    # Regression: a not-found tool call used to leave result=None and crash on r.result.parts.
    call = ToolCallEvent(id="tc_1", name="ghost_tool")
    event = ToolResultsEvent(results=[ToolNotFoundEvent.from_call(call, ToolNotFoundError("ghost_tool"))])

    result = convert_messages([], [event], SerializerCls)

    assert result == [
        {
            "role": "tool",
            "content": "ag2.exceptions.ToolNotFoundError: Tool `ghost_tool` not found\n",
            "tool_name": "ghost_tool",
        }
    ]


def test_compaction_summary_renders_as_user_turn() -> None:
    summary = CompactionSummary(summary="Looked up Paris and Tokyo.", event_count=6)

    result = convert_messages([], [summary], SerializerCls)

    assert result == [{"role": "user", "content": "[Summary of earlier conversation]\nLooked up Paris and Tokyo."}]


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
def test_tool_result_parts_stay_separate_valid_ollama_messages(tool_result: ToolResult, contents: list[str]) -> None:
    event = ToolResultsEvent([ToolResultEvent(parent_id="tc_1", name="lookup", result=tool_result)])

    messages = convert_messages([], [event], SerializerCls)

    assert [Message.model_validate(m).content for m in messages] == contents
    assert messages == [IsPartialDict({"role": "tool", "content": content}) for content in contents]


def test_final_tool_history_replays_each_result_once(final_turn_history: list[BaseEvent]) -> None:
    """A ``final=True`` turn replays both results of its batch exactly once."""
    assert convert_messages([], final_turn_history, SerializerCls) == [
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
