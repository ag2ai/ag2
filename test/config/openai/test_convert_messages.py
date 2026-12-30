# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import base64
from pathlib import Path

import pytest
from fast_depends.library.serializer import SerializerProto

from ag2 import ToolResult
from ag2.compact import CompactionSummary
from ag2.config.openai.mappers import convert_messages, events_to_responses_input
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
    ToolNotFoundEvent,
    ToolResultEvent,
    ToolResultsEvent,
    VideoInput,
)
from ag2.exceptions import ToolNotFoundError, UnsupportedInputError
from ag2.files.types import FileProvider, UploadedFile


@pytest.mark.parametrize(
    ("part", "text"), [(TextInput("hello"), "hello"), (DataInput({"key": "value"}), '{"key":"value"}')]
)
def test_text_input(serializer: SerializerProto, part: Input, text: str) -> None:
    messages = [ModelRequest([part])]

    assert convert_messages(["first", "second"], messages, serializer) == [
        {"role": "system", "content": "first\nsecond"},
        {"role": "user", "content": text},
    ]
    assert events_to_responses_input(messages, serializer) == [
        {"role": "user", "content": [{"type": "input_text", "text": text}]}
    ]


@pytest.mark.parametrize("with_text", [False, True])
def test_image_url(serializer: SerializerProto, with_text: bool) -> None:
    url = "https://example.com/image.png"
    parts: list[Input] = [TextInput("describe this")] if with_text else []
    messages = [ModelRequest([*parts, ImageInput(url=url)])]
    chat_text = [{"type": "text", "text": "describe this"}] if with_text else []
    responses_text = (
        [{"role": "user", "content": [{"type": "input_text", "text": "describe this"}]}] if with_text else []
    )

    assert convert_messages([], messages, serializer) == [
        {"role": "system", "content": ""},
        {"role": "user", "content": [*chat_text, {"type": "image_url", "image_url": {"url": url}}]},
    ]
    assert events_to_responses_input(messages, serializer) == [
        *responses_text,
        {"role": "user", "content": [{"type": "input_image", "image_url": url}]},
    ]


class TestFileIdInput:
    @pytest.mark.parametrize(
        "part",
        [
            FileIdInput("file-1"),
            FileIdInput("file-1", filename="report.pdf"),
            UploadedFile(file_id="file-1", provider=FileProvider.OPENAI),
        ],
    )
    def test_file_id_excludes_filename(self, serializer: SerializerProto, part: FileIdInput) -> None:
        messages = [ModelRequest([part])]
        assert convert_messages([], messages, serializer) == [
            {"role": "system", "content": ""},
            {"role": "user", "content": [{"type": "file", "file": {"file_id": "file-1"}}]},
        ]
        assert events_to_responses_input(messages, serializer) == [
            {"role": "user", "content": [{"type": "input_file", "file_id": "file-1"}]},
        ]

    def test_foreign_provider_rejected(self, serializer: SerializerProto) -> None:
        messages = [ModelRequest([UploadedFile(file_id="file-2", provider=FileProvider.ANTHROPIC)])]
        with pytest.raises(UnsupportedInputError, match="'anthropic'.*openai-completions"):
            convert_messages([], messages, serializer)
        with pytest.raises(UnsupportedInputError, match="'anthropic'.*openai-responses"):
            events_to_responses_input(messages, serializer)


@pytest.mark.parametrize(
    ("part", "error"),
    [
        (AudioInput(url="https://example.com/audio.wav"), "UrlInput.*audio"),
        (VideoInput(data=b"video", media_type="video/mp4"), "BinaryInput.*video"),
        (Input(), "Input"),
    ],
)
def test_unsupported_user_input(serializer: SerializerProto, part: Input, error: str) -> None:
    messages = [ModelRequest([part])]
    with pytest.raises(UnsupportedInputError, match=f"{error}.*openai-completions"):
        convert_messages([], messages, serializer)
    with pytest.raises(UnsupportedInputError, match=f"{error}.*openai-responses"):
        events_to_responses_input(messages, serializer)


class TestAudioBinaryInput:
    @pytest.mark.parametrize(
        ("media_type", "encoding"), [("audio/wav", "wav"), ("audio/mpeg", "mp3"), ("audio/mp3", "mp3")]
    )
    def test_completions(self, serializer: SerializerProto, media_type: str, encoding: str) -> None:
        audio = BinaryInput(b"audio", media_type=media_type, kind=BinaryType.AUDIO)
        assert convert_messages([], [ModelRequest([audio])], serializer) == [
            {"role": "system", "content": ""},
            {
                "role": "user",
                "content": [{"type": "input_audio", "input_audio": {"data": "YXVkaW8=", "format": encoding}}],
            },
        ]

    @pytest.mark.parametrize("media_type", ["audio/flac", "audio/ogg", "audio/aac", "audio/aiff"])
    def test_completions_rejects_other_formats(self, serializer: SerializerProto, media_type: str) -> None:
        audio = BinaryInput(b"audio", media_type=media_type, kind=BinaryType.AUDIO)
        with pytest.raises(UnsupportedInputError, match=f"{media_type}.*openai-completions"):
            convert_messages([], [ModelRequest([audio])], serializer)


class TestImageInput:
    @pytest.mark.parametrize("detail", [None, "low", "high", "auto"])
    def test_detail_placement(self, serializer: SerializerProto, detail: str | None) -> None:
        metadata = {"detail": detail} if detail else {}
        image = BinaryInput(b"image", media_type="image/png", vendor_metadata=metadata, kind=BinaryType.IMAGE)
        url = "data:image/png;base64,aW1hZ2U="
        assert convert_messages([], [ModelRequest([image])], serializer) == [
            {"role": "system", "content": ""},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url, **metadata}}]},
        ]
        assert events_to_responses_input([ModelRequest([image])], serializer) == [
            {"role": "user", "content": [{"type": "input_image", "image_url": url, **metadata}]},
        ]

    def test_original_detail_is_responses_only(self, serializer: SerializerProto) -> None:
        image = BinaryInput(
            b"image", media_type="image/png", vendor_metadata={"detail": "original"}, kind=BinaryType.IMAGE
        )
        assert events_to_responses_input([ModelRequest([image])], serializer) == [
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": "data:image/png;base64,aW1hZ2U=", "detail": "original"}
                ],
            },
        ]
        with pytest.raises(UnsupportedInputError, match="detail='original'.*openai-completions"):
            convert_messages([], [ModelRequest([image])], serializer)

    def test_invalid_detail(self, serializer: SerializerProto) -> None:
        image = BinaryInput(
            b"image", media_type="image/png", vendor_metadata={"detail": "ultra"}, kind=BinaryType.IMAGE
        )
        with pytest.raises(UnsupportedInputError, match="detail='ultra'.*openai-completions"):
            convert_messages([], [ModelRequest([image])], serializer)
        with pytest.raises(UnsupportedInputError, match="detail='ultra'.*openai-responses"):
            events_to_responses_input([ModelRequest([image])], serializer)

    def test_image_path_excludes_filename(self, serializer: SerializerProto, tmp_path: Path) -> None:
        png = tmp_path / "plot.png"
        data = b"\x89PNG\r\n\x1a\nfake"
        png.write_bytes(data)
        messages = [ModelRequest([ImageInput(path=png)])]
        url = f"data:image/png;base64,{base64.b64encode(data).decode()}"
        assert convert_messages([], messages, serializer) == [
            {"role": "system", "content": ""},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]},
        ]
        assert events_to_responses_input(messages, serializer) == [
            {"role": "user", "content": [{"type": "input_image", "image_url": url}]}
        ]

    def test_string_kind_from_legacy_log(self, serializer: SerializerProto) -> None:
        image = BinaryInput(data=b"image", media_type="image/png", kind="image")
        assert events_to_responses_input([ModelRequest([image])], serializer) == [
            {"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,aW1hZ2U="}]},
        ]


class TestDocumentInput:
    def test_url(self, serializer: SerializerProto) -> None:
        url = "https://example.com/document.pdf"
        messages = [ModelRequest([DocumentInput(url=url)])]
        with pytest.raises(UnsupportedInputError, match="UrlInput.*document.*openai-completions"):
            convert_messages([], messages, serializer)
        assert events_to_responses_input(messages, serializer) == [
            {"role": "user", "content": [{"type": "input_file", "file_url": url}]}
        ]

    @pytest.mark.parametrize(
        ("document", "filename"),
        [
            (DocumentInput(data=b"%PDF", media_type="application/pdf"), "file.pdf"),
            (
                BinaryInput(
                    b"%PDF",
                    media_type="application/pdf",
                    vendor_metadata={"filename": "report.pdf"},
                    kind=BinaryType.DOCUMENT,
                ),
                "report.pdf",
            ),
        ],
    )
    def test_inline_document_requires_filename(
        self, serializer: SerializerProto, document: BinaryInput, filename: str
    ) -> None:
        messages = [ModelRequest([document])]
        file = {"file_data": "data:application/pdf;base64,JVBERg==", "filename": filename}
        assert convert_messages([], messages, serializer) == [
            {"role": "system", "content": ""},
            {"role": "user", "content": [{"type": "file", "file": file}]},
        ]
        assert events_to_responses_input(messages, serializer) == [
            {"role": "user", "content": [{"type": "input_file", **file}]}
        ]

    def test_responses_generic_binary_preserves_filename(self, serializer: SerializerProto) -> None:
        part = BinaryInput(b"%PDF", media_type="application/pdf", vendor_metadata={"filename": "test.pdf"})
        assert events_to_responses_input([ModelRequest([part])], serializer) == [
            {
                "role": "user",
                "content": [
                    {"type": "input_file", "file_data": "data:application/pdf;base64,JVBERg==", "filename": "test.pdf"}
                ],
            },
        ]


def _tool_result(result: ToolResult) -> ToolResultsEvent:
    return ToolResultsEvent(results=[ToolResultEvent(parent_id="c1", name="t", result=result)])


@pytest.mark.parametrize(
    ("result", "output"),
    [
        (ToolResult("hello"), "hello"),
        (
            ToolResult(ImageInput(data=b"image", media_type="image/png")),
            [{"type": "input_image", "image_url": "data:image/png;base64,aW1hZ2U="}],
        ),
        (
            ToolResult(ImageInput(url="https://example.com/a.png")),
            [{"type": "input_image", "image_url": "https://example.com/a.png"}],
        ),
        (
            ToolResult(DocumentInput(url="https://example.com/d.pdf")),
            [{"type": "input_file", "file_url": "https://example.com/d.pdf"}],
        ),
        (
            ToolResult(DocumentInput(data=b"%PDF", media_type="application/pdf")),
            [{"type": "input_file", "file_data": "data:application/pdf;base64,JVBERg==", "filename": "file.pdf"}],
        ),
        (
            ToolResult(
                BinaryInput(
                    b"%PDF",
                    media_type="application/pdf",
                    kind=BinaryType.DOCUMENT,
                    vendor_metadata={"filename": "report.pdf"},
                )
            ),
            [{"type": "input_file", "file_data": "data:application/pdf;base64,JVBERg==", "filename": "report.pdf"}],
        ),
        (ToolResult(FileIdInput("file-xyz", filename="r.pdf")), [{"type": "input_file", "file_id": "file-xyz"}]),
        (
            ToolResult("here is an image", ImageInput(data=b"image", media_type="image/png")),
            [
                {"type": "input_text", "text": "here is an image"},
                {"type": "input_image", "image_url": "data:image/png;base64,aW1hZ2U="},
            ],
        ),
        (
            ToolResult(DataInput({"query": "everest"}), ImageInput(url="https://example.com/a.jpg")),
            [
                {"type": "input_text", "text": '{"query":"everest"}'},
                {"type": "input_image", "image_url": "https://example.com/a.jpg"},
            ],
        ),
    ],
    ids=[
        "text",
        "image",
        "image-url",
        "document-url",
        "document",
        "named-document",
        "file-id",
        "text-and-image",
        "data-and-url",
    ],
)
def test_responses_tool_output(
    serializer: SerializerProto, result: ToolResult, output: str | list[dict[str, str]]
) -> None:
    assert events_to_responses_input([_tool_result(result)], serializer) == [
        {"type": "function_call_output", "call_id": "c1", "output": output}
    ]


@pytest.mark.parametrize(
    "part", [AudioInput(data=b"audio", media_type="audio/wav"), AudioInput(url="https://example.com/a.wav"), Input()]
)
def test_unsupported_tool_result(serializer: SerializerProto, part: Input) -> None:
    event = _tool_result(ToolResult(part))
    with pytest.raises(UnsupportedInputError, match="Input.*openai-responses"):
        events_to_responses_input([event], serializer)
    with pytest.raises(UnsupportedInputError, match="Input.*openai-completions"):
        convert_messages([], [event], serializer)


def test_completions_multiblock_tool_result(serializer: SerializerProto) -> None:
    result = _tool_result(ToolResult("lookup", DataInput({"step": 1})))
    assert convert_messages([], [result], serializer) == [
        {"role": "system", "content": ""},
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": [{"type": "text", "text": "lookup"}, {"type": "text", "text": '{"step":1}'}],
        },
    ]


class TestAssistantTurn:
    def test_text_only(self, serializer: SerializerProto) -> None:
        messages = [ModelResponse(message=ModelMessage("Hi."))]
        expected = {"role": "assistant", "content": "Hi."}
        assert events_to_responses_input(messages, serializer) == [expected]
        assert convert_messages([], messages, serializer) == [{"role": "system", "content": ""}, expected]

    @pytest.mark.parametrize(
        ("text", "name", "arguments"),
        [("Checking.", "get_weather", '{"city": "Paris"}'), (None, "now", "{}"), (None, "get_weather", '{"city": ')],
    )
    def test_replays_function_arguments_verbatim(
        self, serializer: SerializerProto, text: str | None, name: str, arguments: str
    ) -> None:
        # A malformed call must replay alongside the tool error, not break the next request.
        call = ToolCallEvent(id="c1", name=name, arguments=arguments)
        messages = [ModelResponse(message=ModelMessage(text) if text else None, tool_calls=ToolCallsEvent([call]))]
        assistant = [{"role": "assistant", "content": text}] if text else []
        assert events_to_responses_input(messages, serializer) == [
            *assistant,
            {"type": "function_call", "call_id": "c1", "name": name, "arguments": arguments},
        ]
        assert convert_messages([], messages, serializer) == [
            {"role": "system", "content": ""},
            {
                "role": "assistant",
                "content": text,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": name, "arguments": arguments}}],
            },
        ]


def test_hallucinated_tool_call_maps_with_error_text(serializer: SerializerProto) -> None:
    call = ToolCallEvent(id="c1", name="ghost_tool")
    messages = [ToolResultsEvent(results=[ToolNotFoundEvent.from_call(call, ToolNotFoundError("ghost_tool"))])]
    error = "ag2.exceptions.ToolNotFoundError: Tool `ghost_tool` not found\n"
    assert events_to_responses_input(messages, serializer) == [
        {"type": "function_call_output", "call_id": "c1", "output": error}
    ]
    assert convert_messages([], messages, serializer) == [
        {"role": "system", "content": ""},
        {"role": "tool", "tool_call_id": "c1", "content": error},
    ]


def test_compaction_summary_renders_as_user_turn(serializer: SerializerProto) -> None:
    summary = CompactionSummary(summary="Looked up Paris and Tokyo.", event_count=6)
    text = "[Summary of earlier conversation]\nLooked up Paris and Tokyo."
    assert convert_messages([], [summary], serializer) == [
        {"role": "system", "content": ""},
        {"role": "user", "content": text},
    ]
    assert events_to_responses_input([summary], serializer) == [
        {"role": "user", "content": [{"type": "input_text", "text": text}]}
    ]


def test_final_tool_history_replays_chat_completions_results(
    final_turn_history: list[BaseEvent], serializer: SerializerProto
) -> None:
    assert convert_messages([], final_turn_history, serializer) == [
        {"role": "system", "content": ""},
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


def test_final_tool_history_replays_responses_results(
    final_turn_history: list[BaseEvent], serializer: SerializerProto
) -> None:
    assert events_to_responses_input(final_turn_history, serializer) == [
        {"role": "user", "content": [{"type": "input_text", "text": "first turn"}]},
        {"type": "function_call", "call_id": "final-call", "name": "finish", "arguments": "{}"},
        {"type": "function_call", "call_id": "lookup-call", "name": "lookup", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "final-call", "output": "sent"},
        {"type": "function_call_output", "call_id": "lookup-call", "output": "lookup result"},
        {"role": "assistant", "content": "sent"},
        {"role": "user", "content": [{"type": "input_text", "text": "second turn"}]},
        {"role": "assistant", "content": "second reply"},
    ]
