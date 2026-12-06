# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import base64

import pytest
from dirty_equals import IsPartialDict
from fast_depends.use import SerializerCls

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
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolNotFoundEvent,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.exceptions import ToolNotFoundError, UnsupportedInputError
from ag2.files.types import FileProvider, UploadedFile


class TestTextInput:
    def test_completions(self) -> None:
        result = convert_messages([], [ModelRequest([TextInput("hello")])], SerializerCls)

        assert result[1] == {"role": "user", "content": "hello"}

    def test_responses(self) -> None:
        result = events_to_responses_input([ModelRequest([TextInput("hello")])], SerializerCls)

        assert result == [{"role": "user", "content": [{"type": "input_text", "text": "hello"}]}]

    def test_completions_text_with_image_url(self) -> None:
        """Text + image in one ModelRequest must produce a single message with content array."""
        image_url = "https://example.com/image.png"
        result = convert_messages(
            [],
            [
                ModelRequest([TextInput("describe this"), ImageInput(url=image_url)]),
            ],
            SerializerCls,
        )

        assert result == [
            {"role": "system", "content": ""},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe this"},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            },
        ]


class TestImageUrlInput:
    IMAGE_URL = "https://example.com/image.png"

    def test_completions(self) -> None:
        result = convert_messages([], [ModelRequest([ImageInput(url=self.IMAGE_URL)])], SerializerCls)

        assert result[1] == {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": self.IMAGE_URL}}],
        }

    def test_responses(self) -> None:
        result = events_to_responses_input([ModelRequest([ImageInput(url=self.IMAGE_URL)])], SerializerCls)

        assert result == [
            {
                "role": "user",
                "content": [{"type": "input_image", "image_url": self.IMAGE_URL}],
            }
        ]


class TestFileIdInput:
    FILE_ID = "file-6F2ksmvXxt4VdoqmHRw6kL"

    def test_completions(self) -> None:
        result = convert_messages([], [ModelRequest([FileIdInput(file_id=self.FILE_ID)])], SerializerCls)

        assert result[1] == {
            "role": "user",
            "content": [{"type": "file", "file": {"file_id": self.FILE_ID}}],
        }

    def test_completions_filename_forbidden_with_file_id(self) -> None:
        """Chat Completions API rejects `filename` when `file_id` is present."""
        result = convert_messages(
            [], [ModelRequest([FileIdInput(file_id=self.FILE_ID, filename="report.pdf")])], SerializerCls
        )

        assert result[1] == {
            "role": "user",
            "content": [{"type": "file", "file": {"file_id": self.FILE_ID}}],
        }

    def test_responses(self) -> None:
        result = events_to_responses_input([ModelRequest([FileIdInput(file_id=self.FILE_ID)])], SerializerCls)

        assert result == [
            {
                "role": "user",
                "content": [{"type": "input_file", "file_id": self.FILE_ID}],
            }
        ]

    def test_responses_with_filename_ignores_filename(self) -> None:
        # OpenAI Responses API rejects file_id + filename together (mutually exclusive).
        result = events_to_responses_input(
            [ModelRequest([FileIdInput(file_id=self.FILE_ID, filename="report.pdf")])], SerializerCls
        )

        assert result == [
            {
                "role": "user",
                "content": [{"type": "input_file", "file_id": self.FILE_ID}],
            }
        ]

    def test_responses_foreign_provider_raises(self) -> None:
        with pytest.raises(UnsupportedInputError, match="'anthropic'.*openai"):
            events_to_responses_input(
                [ModelRequest([UploadedFile(file_id="file_011CNha8", provider=FileProvider.ANTHROPIC)])],
                SerializerCls,
            )

    def test_completions_foreign_provider_raises(self) -> None:
        with pytest.raises(UnsupportedInputError, match="'anthropic'.*openai"):
            convert_messages(
                [],
                [ModelRequest([UploadedFile(file_id="file_011CNha8", provider=FileProvider.ANTHROPIC)])],
                SerializerCls,
            )

    def test_responses_matching_provider_passes(self) -> None:
        result = events_to_responses_input(
            [ModelRequest([UploadedFile(file_id=self.FILE_ID, provider=FileProvider.OPENAI)])],
            SerializerCls,
        )

        assert result == [
            {
                "role": "user",
                "content": [{"type": "input_file", "file_id": self.FILE_ID}],
            }
        ]


class TestAudioUrlInput:
    AUDIO_URL = "https://example.com/audio.wav"

    def test_completions_raises(self) -> None:
        with pytest.raises(UnsupportedInputError, match="UrlInput.*audio.*openai-completions"):
            convert_messages([], [ModelRequest([AudioInput(url=self.AUDIO_URL)])], SerializerCls)

    def test_responses_raises(self) -> None:
        with pytest.raises(UnsupportedInputError, match="UrlInput.*audio.*openai-responses"):
            events_to_responses_input([ModelRequest([AudioInput(url=self.AUDIO_URL)])], SerializerCls)


class TestAudioBinaryInput:
    SAMPLE_BYTES = b"\x00\x01\x02audio"

    def test_completions(self) -> None:
        result = convert_messages(
            [], [ModelRequest([AudioInput(data=self.SAMPLE_BYTES, media_type="audio/wav")])], SerializerCls
        )

        expected_b64 = base64.b64encode(self.SAMPLE_BYTES).decode()
        assert result[1] == {
            "role": "user",
            "content": [{"type": "input_audio", "input_audio": {"data": expected_b64, "format": "wav"}}],
        }

    def test_completions_mp3(self) -> None:
        result = convert_messages(
            [], [ModelRequest([AudioInput(data=self.SAMPLE_BYTES, media_type="audio/mpeg")])], SerializerCls
        )

        expected_b64 = base64.b64encode(self.SAMPLE_BYTES).decode()
        assert result[1] == {
            "role": "user",
            "content": [{"type": "input_audio", "input_audio": {"data": expected_b64, "format": "mp3"}}],
        }

    @pytest.mark.parametrize("media_type", ["audio/flac", "audio/ogg", "audio/aac", "audio/aiff"])
    def test_completions_rejects_formats_the_api_refuses(self, media_type: str) -> None:
        # The API answers these with `400 Invalid value: 'flac'. Supported values are: 'wav' and 'mp3'.`
        with pytest.raises(UnsupportedInputError, match=f"{media_type}.*openai-completions"):
            convert_messages(
                [], [ModelRequest([AudioInput(data=self.SAMPLE_BYTES, media_type=media_type)])], SerializerCls
            )


class TestBinaryInput:
    SAMPLE_BYTES = b"\x89PNG\r\n\x1a\nfake"

    def test_completions(self) -> None:
        result = convert_messages(
            [], [ModelRequest([ImageInput(data=self.SAMPLE_BYTES, media_type="image/png")])], SerializerCls
        )

        expected_url = f"data:image/png;base64,{base64.b64encode(self.SAMPLE_BYTES).decode()}"
        assert result[1] == {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": expected_url}}],
        }

    def test_completions_with_vendor_metadata(self) -> None:
        result = convert_messages(
            [],
            [
                ModelRequest([
                    BinaryInput(
                        data=self.SAMPLE_BYTES,
                        media_type="image/png",
                        vendor_metadata={"detail": "low"},
                        kind=BinaryType.IMAGE,
                    )
                ])
            ],
            SerializerCls,
        )

        expected_url = f"data:image/png;base64,{base64.b64encode(self.SAMPLE_BYTES).decode()}"
        assert result[1] == {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": expected_url, "detail": "low"}}],
        }

    def test_completions_rejects_invalid_detail(self) -> None:
        image = BinaryInput(
            data=self.SAMPLE_BYTES, media_type="image/png", vendor_metadata={"detail": "ultra"}, kind=BinaryType.IMAGE
        )

        with pytest.raises(UnsupportedInputError, match="detail='ultra'.*openai-completions"):
            convert_messages([], [ModelRequest([image])], SerializerCls)

    def test_completions_image_path_no_vendor_leak(self, tmp_path) -> None:
        """ImageInput(path=...) auto-sets vendor_metadata={'filename': ...}; mapper must not leak it."""
        png = tmp_path / "plot.png"
        png.write_bytes(self.SAMPLE_BYTES)

        result = convert_messages([], [ModelRequest([ImageInput(path=str(png))])], SerializerCls)

        image_block = result[1]["content"][0]
        assert image_block == {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{base64.b64encode(self.SAMPLE_BYTES).decode()}"},
        }

    def test_responses(self) -> None:
        result = events_to_responses_input(
            [ModelRequest([ImageInput(data=self.SAMPLE_BYTES, media_type="image/png")])],
            SerializerCls,
        )

        expected_url = f"data:image/png;base64,{base64.b64encode(self.SAMPLE_BYTES).decode()}"
        assert result == [
            {
                "role": "user",
                "content": [{"type": "input_image", "image_url": expected_url}],
            }
        ]

    def test_responses_string_kind_from_legacy_log(self) -> None:
        """Logs persisted before #3084 hold ``kind`` as a raw string; it must still map."""
        part = BinaryInput(data=self.SAMPLE_BYTES, media_type="image/png", kind="image")

        result = events_to_responses_input([ModelRequest([part])], SerializerCls)

        expected_url = f"data:image/png;base64,{base64.b64encode(self.SAMPLE_BYTES).decode()}"
        assert result == [
            {
                "role": "user",
                "content": [{"type": "input_image", "image_url": expected_url}],
            }
        ]

    def test_responses_image_path_no_vendor_leak(self, tmp_path) -> None:
        """ImageInput(path=...) on Responses must produce input_image with no filename leak."""
        png = tmp_path / "plot.png"
        png.write_bytes(self.SAMPLE_BYTES)

        result = events_to_responses_input([ModelRequest([ImageInput(path=str(png))])], SerializerCls)

        assert result == [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{base64.b64encode(self.SAMPLE_BYTES).decode()}",
                    }
                ],
            }
        ]

    def test_responses_image_with_detail(self) -> None:
        """Responses input_image carries 'detail' as a top-level key (schema differs from Chat Completions)."""
        result = events_to_responses_input(
            [
                ModelRequest([
                    BinaryInput(
                        data=self.SAMPLE_BYTES,
                        media_type="image/png",
                        vendor_metadata={"detail": "high"},
                        kind=BinaryType.IMAGE,
                    )
                ])
            ],
            SerializerCls,
        )

        assert result[0]["content"][0] == IsPartialDict({"type": "input_image", "detail": "high"})

    def test_responses_image_with_original_detail(self) -> None:
        image = BinaryInput(
            data=self.SAMPLE_BYTES,
            media_type="image/png",
            vendor_metadata={"detail": "original"},
            kind=BinaryType.IMAGE,
        )

        result = events_to_responses_input([ModelRequest([image])], SerializerCls)

        assert result == [
            {"role": "user", "content": [IsPartialDict({"type": "input_image", "detail": "original"})]},
        ]

    def test_responses_rejects_invalid_detail(self) -> None:
        # The API answers `Invalid value: 'ultra'. Supported values are: 'low', 'high', 'auto', and 'original'.`
        image = BinaryInput(
            data=self.SAMPLE_BYTES, media_type="image/png", vendor_metadata={"detail": "ultra"}, kind=BinaryType.IMAGE
        )

        with pytest.raises(UnsupportedInputError, match="detail='ultra'.*openai-responses"):
            events_to_responses_input([ModelRequest([image])], SerializerCls)

    def test_responses_document_with_vendor_metadata(self) -> None:
        result = events_to_responses_input(
            [
                ModelRequest([
                    BinaryInput(
                        data=self.SAMPLE_BYTES,
                        media_type="application/pdf",
                        vendor_metadata={"filename": "test.pdf"},
                    )
                ])
            ],
            SerializerCls,
        )

        assert result == [
            IsPartialDict({
                "role": "user",
                "content": [IsPartialDict({"type": "input_file", "filename": "test.pdf"})],
            })
        ]


class TestDocumentUrlInput:
    DOC_URL = "https://example.com/document.pdf"

    def test_completions_raises(self) -> None:
        with pytest.raises(UnsupportedInputError, match="UrlInput.*document.*openai-completions"):
            convert_messages([], [ModelRequest([DocumentInput(url=self.DOC_URL)])], SerializerCls)

    def test_responses(self) -> None:
        result = events_to_responses_input([ModelRequest([DocumentInput(url=self.DOC_URL)])], SerializerCls)

        assert result == [
            {
                "role": "user",
                "content": [{"type": "input_file", "file_url": self.DOC_URL}],
            }
        ]


class TestDocumentBinaryInput:
    SAMPLE_BYTES = b"%PDF-1.4 fake"

    def test_completions_infers_filename_from_media_type(self) -> None:
        result = convert_messages(
            [],
            [ModelRequest([DocumentInput(data=self.SAMPLE_BYTES, media_type="application/pdf")])],
            SerializerCls,
        )

        expected_data = f"data:application/pdf;base64,{base64.b64encode(self.SAMPLE_BYTES).decode()}"
        assert result[1] == {
            "role": "user",
            "content": [{"type": "file", "file": {"file_data": expected_data, "filename": "file.pdf"}}],
        }

    def test_completions_uses_vendor_metadata_filename(self) -> None:
        result = convert_messages(
            [],
            [
                ModelRequest([
                    BinaryInput(
                        data=self.SAMPLE_BYTES,
                        media_type="application/pdf",
                        vendor_metadata={"filename": "report.pdf"},
                        kind=BinaryType.DOCUMENT,
                    )
                ])
            ],
            SerializerCls,
        )

        expected_data = f"data:application/pdf;base64,{base64.b64encode(self.SAMPLE_BYTES).decode()}"
        assert result[1] == {
            "role": "user",
            "content": [{"type": "file", "file": {"file_data": expected_data, "filename": "report.pdf"}}],
        }


def test_data_input_in_model_request_becomes_input_text() -> None:
    """DataInput must be serialized to input_text in Responses API ModelRequest."""
    result = events_to_responses_input([ModelRequest([DataInput({"key": "value"})])], SerializerCls)

    assert result == [
        {
            "role": "user",
            "content": [{"type": "input_text", "text": '{"key":"value"}'}],
        }
    ]


class TestResponsesToolResult:
    """Tool-result output supports text, image, file and file_id parts."""

    def test_text_only_stays_string(self) -> None:
        event = ToolResultsEvent(results=[ToolResultEvent(parent_id="c1", name="t", result=ToolResult("hello"))])
        result = events_to_responses_input([event], SerializerCls)

        assert result == [{"type": "function_call_output", "call_id": "c1", "output": "hello"}]

    def test_image_binary_becomes_input_image_block(self) -> None:
        png = b"\x89PNG\r\n"
        event = ToolResultsEvent(
            results=[
                ToolResultEvent(
                    parent_id="c1",
                    name="t",
                    result=ToolResult(ImageInput(data=png, media_type="image/png")),
                )
            ]
        )
        result = events_to_responses_input([event], SerializerCls)

        expected_url = f"data:image/png;base64,{base64.b64encode(png).decode()}"
        assert result == [
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [{"type": "input_image", "image_url": expected_url}],
            }
        ]

    def test_image_url_becomes_input_image_block(self) -> None:
        event = ToolResultsEvent(
            results=[
                ToolResultEvent(
                    parent_id="c1",
                    name="t",
                    result=ToolResult(ImageInput(url="https://example.com/a.png")),
                )
            ]
        )
        result = events_to_responses_input([event], SerializerCls)

        assert result == [
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [{"type": "input_image", "image_url": "https://example.com/a.png"}],
            }
        ]

    def test_document_url_becomes_input_file_url_block(self) -> None:
        """UrlInput(DOCUMENT) → input_file with file_url; filename is forbidden by the API here."""
        event = ToolResultsEvent(
            results=[
                ToolResultEvent(
                    parent_id="c1",
                    name="t",
                    result=ToolResult(DocumentInput(url="https://example.com/d.pdf")),
                )
            ]
        )
        result = events_to_responses_input([event], SerializerCls)

        assert result == [
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [{"type": "input_file", "file_url": "https://example.com/d.pdf"}],
            }
        ]

    def test_document_binary_becomes_input_file_with_filename(self) -> None:
        """BinaryInput(DOCUMENT) → input_file with file_data; API requires filename."""
        event = ToolResultsEvent(
            results=[
                ToolResultEvent(
                    parent_id="c1",
                    name="t",
                    result=ToolResult(DocumentInput(data=b"%PDF-1.4", media_type="application/pdf")),
                )
            ]
        )
        result = events_to_responses_input([event], SerializerCls)

        expected_data = f"data:application/pdf;base64,{base64.b64encode(b'%PDF-1.4').decode()}"
        assert result == [
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [{"type": "input_file", "file_data": expected_data, "filename": "file.pdf"}],
            }
        ]

    def test_document_binary_uses_vendor_filename(self) -> None:
        """Custom filename via vendor_metadata is preserved in tool-result output."""
        event = ToolResultsEvent(
            results=[
                ToolResultEvent(
                    parent_id="c1",
                    name="t",
                    result=ToolResult(
                        BinaryInput(
                            data=b"%PDF-1.4",
                            media_type="application/pdf",
                            kind=BinaryType.DOCUMENT,
                            vendor_metadata={"filename": "report.pdf"},
                        )
                    ),
                )
            ]
        )
        result = events_to_responses_input([event], SerializerCls)

        assert result == [
            IsPartialDict({
                "type": "function_call_output",
                "call_id": "c1",
                "output": [IsPartialDict({"type": "input_file", "filename": "report.pdf"})],
            })
        ]

    def test_file_id_becomes_input_file_block(self) -> None:
        """Only file_id is accepted (filename is rejected as mutually exclusive by the API)."""
        event = ToolResultsEvent(
            results=[
                ToolResultEvent(
                    parent_id="c1",
                    name="t",
                    result=ToolResult(FileIdInput(file_id="file-xyz", filename="r.pdf")),
                )
            ]
        )
        result = events_to_responses_input([event], SerializerCls)

        assert result == [
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [{"type": "input_file", "file_id": "file-xyz"}],
            }
        ]

    def test_mixed_text_and_image(self) -> None:
        # Responses API rejects 'output_text' inside function_call_output.output;
        # only input_text / input_image / input_file / scoped_content are allowed.
        png = b"\x89PNG\r\n"
        event = ToolResultsEvent(
            results=[
                ToolResultEvent(
                    parent_id="c1",
                    name="t",
                    result=ToolResult("here is an image", ImageInput(data=png, media_type="image/png")),
                )
            ]
        )
        result = events_to_responses_input([event], SerializerCls)

        expected_url = f"data:image/png;base64,{base64.b64encode(png).decode()}"
        assert result == [
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [
                    {"type": "input_text", "text": "here is an image"},
                    {"type": "input_image", "image_url": expected_url},
                ],
            }
        ]

    def test_data_input_with_image_url(self) -> None:
        event = ToolResultsEvent(
            results=[
                ToolResultEvent(
                    parent_id="c1",
                    name="t",
                    result=ToolResult(
                        DataInput({"query": "everest"}),
                        ImageInput(url="https://example.com/a.jpg"),
                    ),
                )
            ]
        )
        result = events_to_responses_input([event], SerializerCls)

        assert result == [
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [
                    {"type": "input_text", "text": '{"query":"everest"}'},
                    {"type": "input_image", "image_url": "https://example.com/a.jpg"},
                ],
            }
        ]

    def test_audio_binary_raises(self) -> None:
        event = ToolResultsEvent(
            results=[
                ToolResultEvent(
                    parent_id="c1",
                    name="t",
                    result=ToolResult(AudioInput(data=b"\x00", media_type="audio/wav")),
                )
            ]
        )
        with pytest.raises(UnsupportedInputError, match="BinaryInput.*openai-responses"):
            events_to_responses_input([event], SerializerCls)


class TestResponsesAssistantTurn:
    def test_text_replays_as_a_string_message(self) -> None:
        result = events_to_responses_input([ModelResponse(message=TextInput("Hi."))], SerializerCls)

        assert result == [{"role": "assistant", "content": "Hi."}]

    def test_text_then_function_calls(self) -> None:
        response = ModelResponse(
            message=TextInput("Checking."),
            tool_calls=ToolCallsEvent([ToolCallEvent(id="c1", name="get_weather", arguments='{"city": "Paris"}')]),
        )

        result = events_to_responses_input([response], SerializerCls)

        assert result == [
            {"role": "assistant", "content": "Checking."},
            {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": '{"city": "Paris"}'},
        ]

    def test_function_calls_without_text(self) -> None:
        response = ModelResponse(tool_calls=ToolCallsEvent([ToolCallEvent(id="c1", name="now")]))

        result = events_to_responses_input([response], SerializerCls)

        assert result == [{"type": "function_call", "call_id": "c1", "name": "now", "arguments": "{}"}]


class TestCompletionsAssistantTurn:
    def test_text_and_tool_calls(self) -> None:
        response = ModelResponse(
            message=TextInput("Checking the weather."),
            tool_calls=ToolCallsEvent([ToolCallEvent(id="c1", name="get_weather", arguments='{"city": "Paris"}')]),
        )

        result = convert_messages([], [response], SerializerCls)

        assert result[1] == {
            "role": "assistant",
            "content": "Checking the weather.",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
            ],
        }

    def test_tool_calls_without_text(self) -> None:
        response = ModelResponse(tool_calls=ToolCallsEvent([ToolCallEvent(id="c1", name="now")]))

        result = convert_messages([], [response], SerializerCls)

        assert result[1] == {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "now", "arguments": "{}"}}],
        }

    def test_malformed_json_tool_call_replays_raw_arguments(self) -> None:
        """A model turn whose tool call carries malformed JSON must still
        replay: the execution side already turned it into a ToolErrorEvent,
        so re-parsing the arguments here must not brick the conversation."""
        response = ModelResponse(
            tool_calls=ToolCallsEvent([ToolCallEvent(id="c1", name="get_weather", arguments='{"city": ')]),
        )

        result = convert_messages([], [response], SerializerCls)

        assert result[1] == {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": '}},
            ],
        }

    def test_text_only(self) -> None:
        result = convert_messages([], [ModelResponse(message=TextInput("Hi."))], SerializerCls)

        assert result[1] == {"role": "assistant", "content": "Hi."}


def _hallucinated_tool_call() -> ToolResultsEvent:
    # Regression fixture: a not-found tool call used to leave result=None and crash on r.result.parts.
    call = ToolCallEvent(id="c1", name="ghost_tool")
    return ToolResultsEvent(results=[ToolNotFoundEvent.from_call(call, ToolNotFoundError("ghost_tool"))])


def test_responses_hallucinated_tool_call_maps_with_error_text() -> None:
    result = events_to_responses_input([_hallucinated_tool_call()], SerializerCls)

    assert result == [
        {
            "type": "function_call_output",
            "call_id": "c1",
            "output": "ag2.exceptions.ToolNotFoundError: Tool `ghost_tool` not found\n",
        }
    ]


def test_completions_hallucinated_tool_call_maps_with_error_text() -> None:
    result = convert_messages([], [_hallucinated_tool_call()], SerializerCls)

    assert result == [
        {"content": "", "role": "system"},
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": "ag2.exceptions.ToolNotFoundError: Tool `ghost_tool` not found\n",
        },
    ]


def test_compaction_summary_renders_as_user_turn() -> None:
    summary = CompactionSummary(summary="Looked up Paris and Tokyo.", event_count=6)
    text = "[Summary of earlier conversation]\nLooked up Paris and Tokyo."

    completions = convert_messages([], [summary], SerializerCls)
    assert completions[-1] == {"role": "user", "content": text}

    responses = events_to_responses_input([summary], SerializerCls)
    assert responses == [{"role": "user", "content": [{"type": "input_text", "text": text}]}]


def test_final_tool_history_replays_chat_completions_results(final_turn_history: list[BaseEvent]) -> None:
    """A ``final=True`` turn replays both results of its batch exactly once."""
    assert convert_messages([], final_turn_history, SerializerCls) == [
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


def test_final_tool_history_replays_responses_results(final_turn_history: list[BaseEvent]) -> None:
    """A ``final=True`` turn replays both results of its batch exactly once."""
    assert events_to_responses_input(final_turn_history, SerializerCls) == [
        {"role": "user", "content": [{"type": "input_text", "text": "first turn"}]},
        {"type": "function_call", "call_id": "final-call", "name": "finish", "arguments": "{}"},
        {"type": "function_call", "call_id": "lookup-call", "name": "lookup", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "final-call", "output": "sent"},
        {"type": "function_call_output", "call_id": "lookup-call", "output": "lookup result"},
        {"role": "assistant", "content": "sent"},
        {"role": "user", "content": [{"type": "input_text", "text": "second turn"}]},
        {"role": "assistant", "content": "second reply"},
    ]
