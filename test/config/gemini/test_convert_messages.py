# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from fast_depends.pydantic import PydanticSerializer
from google.genai import types

from ag2 import ToolResult
from ag2.compact import CompactionSummary
from ag2.config.gemini.events import GeminiServerToolCallEvent, GeminiServerToolResultEvent
from ag2.config.gemini.mappers import SKIP_THOUGHT_SIGNATURE, convert_messages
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
    ToolNotFoundEvent,
    ToolResultEvent,
    ToolResultsEvent,
    UrlInput,
    VideoInput,
)
from ag2.exceptions import ToolNotFoundError, UnsupportedInputError
from ag2.files.types import FileProvider, UploadedFile


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [("", {}), (None, {}), ('{"category": ', {}), ("[]", {}), ('{"category": "books"}', {"category": "books"})],
)
def test_replay_tool_arguments(arguments: str | None, expected: dict[str, str]) -> None:
    # Persisted histories may include null, incomplete JSON or non-object arguments.
    call = ToolCallEvent.from_dict({"id": "tc_1", "name": "list_items", "arguments": arguments})
    messages = [ModelResponse(tool_calls=ToolCallsEvent([call]))]
    assert convert_messages(messages, PydanticSerializer()) == [
        types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(id="tc_1", name="list_items", args=expected),
                    thought_signature=SKIP_THOUGHT_SIGNATURE,
                ),
            ],
        )
    ]


@pytest.mark.parametrize(
    ("part", "mime_type"),
    [
        (ImageInput("https://example.com/image.PNG?q=1"), "image/png"),
        (AudioInput("https://example.com/audio.wav"), "audio/wav"),
        (DocumentInput("https://example.com/doc.pdf"), "application/pdf"),
        (VideoInput("https://example.com/clip.mp4"), "video/mp4"),
        (VideoInput("https://www.youtube.com/watch?v=abc"), None),
    ],
)
def test_media_url(part: UrlInput, mime_type: str | None) -> None:
    from_url = convert_messages([ModelRequest([part])], PydanticSerializer())
    assert from_url == [
        types.Content(role="user", parts=[types.Part(file_data=types.FileData(file_uri=part.url, mime_type=mime_type))])
    ]


@pytest.mark.parametrize(
    ("part", "mime_type"),
    [
        (ImageInput(data=b"png", media_type="image/png"), "image/png"),
        (AudioInput(data=b"wav", media_type="audio/wav"), "audio/wav"),
        (AudioInput(data=b"mp3", media_type="audio/mpeg"), "audio/mpeg"),
        (AudioInput(data=b"ogg", media_type="audio/ogg"), "audio/ogg"),
        (DocumentInput(data=b"%PDF-1.4", media_type="application/pdf"), "application/pdf"),
        (VideoInput(data=b"video", media_type="video/mp4"), "video/mp4"),
    ],
)
def test_media_bytes(part: BinaryInput, mime_type: str) -> None:
    assert convert_messages([ModelRequest([part])], PydanticSerializer()) == [
        types.Content(
            role="user",
            parts=[
                types.Part(inline_data=types.Blob(data=part.data, mime_type=mime_type)),
            ],
        )
    ]


class TestVendorMetadata:
    @pytest.mark.parametrize(
        ("metadata", "expected"),
        [
            ({"media_resolution": "MEDIA_RESOLUTION_LOW"}, {"media_resolution": {"level": "MEDIA_RESOLUTION_LOW"}}),
            ({"media_resolution": {"num_tokens": 64}}, {"media_resolution": {"num_tokens": 64}}),
            (
                {"media_resolution": types.PartMediaResolution(num_tokens=128)},
                {"media_resolution": {"num_tokens": 128}},
            ),
        ],
    )
    def test_media_resolution(self, metadata: dict[str, object], expected: dict[str, object]) -> None:
        part = BinaryInput(b"png", media_type="image/png", vendor_metadata=metadata)
        [content] = convert_messages([ModelRequest([part])], PydanticSerializer())
        assert content.model_dump(exclude_none=True) == {
            "role": "user",
            "parts": [{"inline_data": {"data": b"png", "mime_type": "image/png"}, **expected}],
        }

    @pytest.mark.parametrize(
        "metadata",
        [
            {"fps": 5, "start_offset": "10s", "end_offset": "30s"},
            types.VideoMetadata(fps=5, start_offset="10s", end_offset="30s"),
        ],
    )
    def test_video_metadata(self, metadata: types.VideoMetadata | dict[str, object]) -> None:
        part = BinaryInput(b"video", media_type="video/mp4", vendor_metadata={"video_metadata": metadata})
        [content] = convert_messages([ModelRequest([part])], PydanticSerializer())
        assert content.model_dump(exclude_none=True) == {
            "role": "user",
            "parts": [
                {
                    "inline_data": {"data": b"video", "mime_type": "video/mp4"},
                    "video_metadata": {"fps": 5.0, "start_offset": "10s", "end_offset": "30s"},
                }
            ],
        }

    def test_display_name(self) -> None:
        part = BinaryInput(b"png", media_type="image/png", vendor_metadata={"display_name": "my_photo.png"})
        assert convert_messages([ModelRequest([part])], PydanticSerializer()) == [
            types.Content(
                role="user",
                parts=[
                    types.Part(inline_data=types.Blob(data=b"png", mime_type="image/png", display_name="my_photo.png")),
                ],
            )
        ]


def test_multiple_inputs_keep_order_in_one_content() -> None:
    request = ModelRequest([
        TextInput("Describe these images."),
        ImageInput("https://example.com/a.png"),
        ImageInput("https://example.com/b.jpg"),
        ImageInput(data=b"png", media_type="image/png"),
    ])
    [content] = convert_messages([request], PydanticSerializer())
    assert content.model_dump(exclude_none=True) == {
        "role": "user",
        "parts": [
            {"text": "Describe these images."},
            {"file_data": {"file_uri": "https://example.com/a.png", "mime_type": "image/png"}},
            {"file_data": {"file_uri": "https://example.com/b.jpg", "mime_type": "image/jpeg"}},
            {"inline_data": {"data": b"png", "mime_type": "image/png"}},
        ],
    }


@pytest.mark.parametrize("file", [FileIdInput("files/abc"), UploadedFile("files/abc", provider=FileProvider.GEMINI)])
def test_file_id_maps_to_gemini_uri(file: FileIdInput) -> None:
    assert convert_messages([ModelRequest([file])], PydanticSerializer()) == [
        types.Content(
            role="user",
            parts=[
                types.Part(
                    file_data=types.FileData(file_uri="https://generativelanguage.googleapis.com/v1beta/files/abc")
                ),
            ],
        )
    ]


@pytest.mark.parametrize(
    ("part", "match"),
    [(UploadedFile("file-123", provider=FileProvider.OPENAI), "openai.*gemini"), (Input(), "Input.*gemini")],
)
def test_unsupported_request_inputs(part: Input, match: str) -> None:
    with pytest.raises(UnsupportedInputError, match=match):
        convert_messages([ModelRequest([part])], PydanticSerializer())


class TestToolResult:
    @pytest.mark.parametrize(
        ("result", "expected"),
        [
            (ToolResult("hello"), {"response": {"result": "hello"}}),
            (ToolResult("a", "b"), {"response": {"result": ["a", "b"]}}),
            (ToolResult(DataInput({"n": 2})), {"response": {"result": '{"n":2}'}}),
            (
                ToolResult(ImageInput("https://example.com/i.png")),
                {
                    "response": {},
                    "parts": [{"file_data": {"file_uri": "https://example.com/i.png", "mime_type": "image/png"}}],
                },
            ),
            (
                ToolResult(ImageInput(data=b"png", media_type="image/png")),
                {"response": {}, "parts": [{"inline_data": {"data": b"png", "mime_type": "image/png"}}]},
            ),
            (
                ToolResult(DocumentInput("https://example.com/doc.pdf")),
                {
                    "response": {},
                    "parts": [
                        {"file_data": {"file_uri": "https://example.com/doc.pdf", "mime_type": "application/pdf"}}
                    ],
                },
            ),
            (
                ToolResult(DocumentInput(data=b"pdf", media_type="application/pdf")),
                {"response": {}, "parts": [{"inline_data": {"data": b"pdf", "mime_type": "application/pdf"}}]},
            ),
            (
                ToolResult("caption", ImageInput("https://example.com/i.png")),
                {
                    "response": {"result": "caption"},
                    "parts": [{"file_data": {"file_uri": "https://example.com/i.png", "mime_type": "image/png"}}],
                },
            ),
        ],
        ids=["text", "multiple-text", "data", "image-url", "image-bytes", "pdf-url", "pdf-bytes", "mixed"],
    )
    def test_function_response(self, result: ToolResult, expected: dict[str, object]) -> None:
        event = ToolResultsEvent([ToolResultEvent(parent_id="tc_1", name="t", result=result)])
        [content] = convert_messages([event], PydanticSerializer())
        assert content.model_dump(exclude_none=True) == {
            "role": "user",
            "parts": [{"function_response": {"id": "tc_1", "name": "t", **expected}}],
        }

    @pytest.mark.parametrize(
        "part",
        [
            AudioInput("https://x/a.wav"),
            VideoInput("https://x/v.mp4"),
            AudioInput(data=b"audio", media_type="audio/wav"),
            FileIdInput("file-abc"),
        ],
    )
    def test_unsupported_media(self, part: Input) -> None:
        event = ToolResultsEvent([ToolResultEvent(parent_id="tc_1", name="t", result=ToolResult(part))])
        with pytest.raises(UnsupportedInputError, match=f"{type(part).__name__}.*gemini"):
            convert_messages([event], PydanticSerializer())

    def test_hallucinated_tool_call_maps_with_error_text(self) -> None:
        call = ToolCallEvent(id="tc_1", name="ghost_tool")
        event = ToolResultsEvent([ToolNotFoundEvent.from_call(call, ToolNotFoundError("ghost_tool"))])
        [content] = convert_messages([event], PydanticSerializer())
        assert content.model_dump(exclude_none=True) == {
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "id": "tc_1",
                        "name": "ghost_tool",
                        "response": {"result": "ag2.exceptions.ToolNotFoundError: Tool `ghost_tool` not found\n"},
                    }
                }
            ],
        }


class TestBuiltinToolEventReplay:
    @pytest.mark.parametrize("prefix", [None, "Calculating"])
    def test_code_execution_pair_stacks_into_one_model_content(self, prefix: str | None) -> None:
        code = types.Part(executable_code=types.ExecutableCode(code="print(2)", language=types.Language.PYTHON))
        result = types.Part(
            code_execution_result=types.CodeExecutionResult(outcome=types.Outcome.OUTCOME_OK, output="2\n")
        )
        call = GeminiServerToolCallEvent.from_executable_code(code)
        assert call is not None
        output = GeminiServerToolResultEvent.from_code_execution_result(result, parent_id=call.id)
        assert output is not None
        messages = [ModelResponse(ModelMessage(prefix) if prefix else None), call, output]
        expected = [types.Part(text=prefix)] if prefix else []
        assert convert_messages(messages, PydanticSerializer()) == [
            types.Content(role="model", parts=[*expected, code, result])
        ]

    def test_grounding_only_events_are_skipped(self) -> None:
        gm = types.GroundingMetadata(web_search_queries=["bitcoin"])
        call = GeminiServerToolCallEvent.from_grounding(gm, name="web_search")
        result = GeminiServerToolResultEvent.from_grounding(gm, parent_id=call.id, name="web_search")
        assert convert_messages([call, result], PydanticSerializer()) == []


def test_summary_leads_a_tool_cycle_with_a_user_turn() -> None:
    summary = CompactionSummary(summary="Looked up Paris and Tokyo.", event_count=6)
    call = ToolCallEvent(id="c9", name="get_weather", arguments='{"city": "NYC"}')
    events = [
        summary,
        ModelResponse(tool_calls=ToolCallsEvent([call])),
        ToolResultsEvent([ToolResultEvent.from_call(call, ToolResult("21C"))]),
    ]
    assert convert_messages(events, PydanticSerializer()) == [
        types.Content(
            role="user", parts=[types.Part(text="[Summary of earlier conversation]\nLooked up Paris and Tokyo.")]
        ),
        types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(id="c9", name="get_weather", args={"city": "NYC"}),
                    thought_signature=SKIP_THOUGHT_SIGNATURE,
                )
            ],
        ),
        types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(id="c9", name="get_weather", response={"result": "21C"})
                )
            ],
        ),
    ]


def test_final_tool_history_replays_each_result_once(final_turn_history: list[BaseEvent]) -> None:
    assert convert_messages(final_turn_history, PydanticSerializer()) == [
        types.Content(role="user", parts=[types.Part(text="first turn")]),
        types.Content(
            role="model",
            parts=[
                types.Part(function_call=types.FunctionCall(id="final-call", name="finish", args={})),
                types.Part(function_call=types.FunctionCall(id="lookup-call", name="lookup", args={})),
            ],
        ),
        types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="final-call", name="finish", response={"result": "sent"}
                    )
                ),
                types.Part(
                    function_response=types.FunctionResponse(
                        id="lookup-call", name="lookup", response={"result": "lookup result"}
                    )
                ),
            ],
        ),
        types.Content(role="model", parts=[types.Part(text="sent")]),
        types.Content(role="user", parts=[types.Part(text="second turn")]),
        types.Content(role="model", parts=[types.Part(text="second reply")]),
    ]
