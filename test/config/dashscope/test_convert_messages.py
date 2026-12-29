# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from fast_depends.pydantic import PydanticSerializer

from ag2 import ToolResult
from ag2.compact import CompactionSummary
from ag2.config.dashscope.mappers import convert_messages
from ag2.events import (
    AudioInput,
    BaseEvent,
    BinaryInput,
    DataInput,
    DocumentInput,
    FileIdInput,
    ImageInput,
    Input,
    ModelRequest,
    ModelResponse,
    MultipartModelMessage,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolNotFoundEvent,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.exceptions import ToolNotFoundError, UnsupportedInputError


def _tool_results(parts: list[Input]) -> ToolResultsEvent:
    return ToolResultsEvent([ToolResultEvent(parent_id="tc_1", name="lookup", result=ToolResult(parts=parts))])


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        pytest.param([TextInput("hello")], "hello", id="text"),
        pytest.param([DataInput({"city": "Tokyo"})], '{"city":"Tokyo"}', id="data"),
        pytest.param([TextInput("a"), TextInput("b")], [{"text": "a"}, {"text": "b"}], id="two-text-blocks"),
        pytest.param(
            [ImageInput(url="https://example.com/image.png")], [{"image": "https://example.com/image.png"}], id="url"
        ),
        pytest.param(
            [ImageInput(data=b"\x89PNG\r\n", media_type="image/png")],
            [{"image": "data:image/png;base64,iVBORw0K"}],
            id="inline-image",
        ),
        pytest.param(
            [TextInput("describe"), ImageInput(url="https://example.com/image.png")],
            [{"text": "describe"}, {"image": "https://example.com/image.png"}],
            id="text-and-image",
        ),
    ],
)
class TestContentBlocks:
    def test_user_message(self, parts: list[Input], expected: str | list[dict[str, str]]) -> None:
        messages = convert_messages([], [ModelRequest(parts)], PydanticSerializer())

        assert messages == [{"role": "user", "content": expected}]

    def test_tool_result(self, parts: list[Input], expected: str | list[dict[str, str]]) -> None:
        messages = convert_messages([], [_tool_results(parts)], PydanticSerializer())

        assert messages == [{"role": "tool", "tool_call_id": "tc_1", "content": expected}]


@pytest.mark.parametrize(
    "part",
    [
        pytest.param(AudioInput(url="https://example.com/audio.wav"), id="audio-url"),
        pytest.param(DocumentInput(url="https://example.com/doc.pdf"), id="document-url"),
        pytest.param(DocumentInput(data=b"%PDF", media_type="application/pdf"), id="document-bytes"),
        pytest.param(FileIdInput(file_id="file-abc123"), id="file-id"),
        pytest.param(BinaryInput(data=b"data", media_type="application/octet-stream"), id="binary"),
    ],
)
class TestUnsupportedInput:
    def test_user_message(self, part: Input) -> None:
        with pytest.raises(UnsupportedInputError, match=f"`{type(part).__name__}`.*`dashscope`"):
            convert_messages([], [ModelRequest([part])], PydanticSerializer())

    def test_tool_result(self, part: Input) -> None:
        with pytest.raises(UnsupportedInputError, match=f"`{type(part).__name__}`.*`dashscope`"):
            convert_messages([], [_tool_results([part])], PydanticSerializer())


def test_skips_empty_request_between_system_prompt_and_summary() -> None:
    summary = CompactionSummary(summary="Looked up Paris and Tokyo.", event_count=6)

    messages = convert_messages(["Be brief."], [ModelRequest([]), summary], PydanticSerializer())

    assert messages == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "[Summary of earlier conversation]\nLooked up Paris and Tokyo."},
    ]


def test_replay_multipart_assistant_preserves_blocks_and_tool_call() -> None:
    arguments = '{"text": "ok"}'
    call = ToolCallEvent(id="tc_1", name="echo", arguments=arguments)
    response = ModelResponse(MultipartModelMessage(["First. ", "Second."]), tool_calls=ToolCallsEvent([call]))
    tool_result = ToolResultsEvent(results=[ToolResultEvent(parent_id="tc_1", name="echo", result=ToolResult("ok"))])
    final = ModelResponse(MultipartModelMessage(["All ", "done."]))

    messages = convert_messages([], [response, tool_result, final], PydanticSerializer())

    assert messages == [
        {
            "role": "assistant",
            "content": [{"text": "First. "}, {"text": "Second."}],
            "tool_calls": [{"id": "tc_1", "type": "function", "function": {"name": "echo", "arguments": arguments}}],
        },
        {"role": "tool", "tool_call_id": "tc_1", "content": "ok"},
        {"role": "assistant", "content": [{"text": "All "}, {"text": "done."}]},
    ]


def test_replay_preserves_malformed_arguments_and_their_tool_error() -> None:
    arguments = '{"city": "Par'
    call = ToolCallEvent(id="tc_1", name="get_weather", arguments=arguments)
    response = ModelResponse(tool_calls=ToolCallsEvent([call]))
    error = ToolErrorEvent.from_call(call, ValueError("Invalid arguments"))

    messages = convert_messages([], [response, ToolResultsEvent([error])], PydanticSerializer())

    assert messages == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "tc_1", "type": "function", "function": {"name": "get_weather", "arguments": arguments}},
            ],
        },
        {"role": "tool", "tool_call_id": "tc_1", "content": "ValueError: Invalid arguments\n"},
    ]


def test_hallucinated_tool_call_maps_with_error_text() -> None:
    call = ToolCallEvent(id="tc_1", name="ghost_tool")
    event = ToolResultsEvent(results=[ToolNotFoundEvent.from_call(call, ToolNotFoundError("ghost_tool"))])

    result = convert_messages([], [event], PydanticSerializer())

    assert result == [
        {
            "role": "tool",
            "tool_call_id": "tc_1",
            "content": "ag2.exceptions.ToolNotFoundError: Tool `ghost_tool` not found\n",
        }
    ]


def test_final_tool_history_replays_each_result_once(final_turn_history: list[BaseEvent]) -> None:
    """A ``final=True`` turn replays both results of its batch exactly once."""
    assert convert_messages([], final_turn_history, PydanticSerializer()) == [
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
