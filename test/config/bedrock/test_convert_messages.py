# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from dirty_equals import IsJson
from fast_depends.pydantic import PydanticSerializer

from ag2 import ToolResult
from ag2.compact import CompactionSummary
from ag2.config.bedrock.mappers import convert_messages
from ag2.events import (
    BaseEvent,
    BinaryInput,
    BinaryType,
    DataInput,
    DocumentInput,
    ImageInput,
    Input,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    MultipartModelMessage,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolResultEvent,
    ToolResultsEvent,
    VideoInput,
)
from ag2.exceptions import UnsupportedInputError


def _response(arguments: str = "{}", text: str | None = None) -> ModelResponse:
    return ModelResponse(
        message=ModelMessage(text) if text else None,
        tool_calls=ToolCallsEvent([ToolCallEvent(id="tc_1", name="list_items", arguments=arguments)]),
    )


def _result(content: str | Input = "ok") -> ToolResultsEvent:
    return ToolResultsEvent([ToolResultEvent(parent_id="tc_1", name="list_items", result=ToolResult(content))])


@pytest.mark.parametrize(
    ("part", "block"),
    [
        pytest.param(TextInput("apple, banana"), {"text": "apple, banana"}, id="text"),
        pytest.param(
            DataInput({"category": "books", "limit": 3}), {"text": IsJson({"category": "books", "limit": 3})}, id="data"
        ),
        pytest.param(
            ImageInput(data=b"png", media_type="image/png"),
            {"image": {"format": "png", "source": {"bytes": b"png"}}},
            id="png",
        ),
        pytest.param(
            ImageInput(data=b"img", media_type="image/jpeg"),
            {"image": {"format": "jpeg", "source": {"bytes": b"img"}}},
            id="jpeg",
        ),
        pytest.param(
            DocumentInput(data=b"pdf", media_type="application/pdf"),
            {"document": {"format": "pdf", "name": "document", "source": {"bytes": b"pdf"}}},
            id="document",
        ),
        pytest.param(
            BinaryInput(
                b"pdf",
                media_type="application/pdf",
                vendor_metadata={"filename": "Q3 report!.pdf"},
                kind=BinaryType.DOCUMENT,
            ),
            {"document": {"format": "pdf", "name": "Q3 report pdf", "source": {"bytes": b"pdf"}}},
            id="sanitized-document-name",
        ),
        pytest.param(
            VideoInput(data=b"video", media_type="video/quicktime"),
            {"video": {"format": "mov", "source": {"bytes": b"video"}}},
            id="video",
        ),
    ],
)
def test_input_in_user_message_and_tool_result(part: Input, block: dict[str, object]) -> None:
    events = [ModelRequest([part]), _response(), _result(part)]

    assert convert_messages(events, PydanticSerializer()) == [
        {"role": "user", "content": [block]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "tc_1", "name": "list_items", "input": {}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "tc_1", "content": [block]}}]},
    ]


@pytest.mark.parametrize("tool_result", [False, True], ids=["message", "tool-result"])
@pytest.mark.parametrize(
    ("part", "kind"),
    [
        (ImageInput("https://example.com/image.png"), "UrlInput"),
        (ImageInput(file_id="file-abc123"), "FileIdInput"),
        (BinaryInput(b"img", media_type="image/tiff", kind=BinaryType.IMAGE), "image/tiff"),
        (BinaryInput(b"doc", media_type="application/rtf", kind=BinaryType.DOCUMENT), "application/rtf"),
        (BinaryInput(b"video", media_type="video/avi", kind=BinaryType.VIDEO), "video/avi"),
        (BinaryInput(b"wav", media_type="audio/wav", kind=BinaryType.AUDIO), "audio"),
    ],
)
def test_unsupported_input(part: Input, kind: str, tool_result: bool) -> None:
    events: list[BaseEvent] = [_response(), _result(part)] if tool_result else [ModelRequest([part])]

    with pytest.raises(UnsupportedInputError, match=f"{kind}.*`bedrock`"):
        convert_messages(events, PydanticSerializer())


class TestModelResponse:
    def test_text_only(self) -> None:
        response = ModelResponse(message=ModelMessage("hi there"))
        assert convert_messages([ModelRequest([TextInput("hi")]), response], PydanticSerializer()) == [
            {"role": "user", "content": [{"text": "hi"}]},
            {"role": "assistant", "content": [{"text": "hi there"}]},
        ]

    @pytest.mark.parametrize("parts", [["Let me check."], ["Let me check. ", "One moment."]])
    def test_text_and_tool_use(self, parts: list[str]) -> None:
        response = _response('{"category": "books"}', text=parts[0])
        if len(parts) > 1:
            response.message = MultipartModelMessage(parts)
        events = [ModelRequest([TextInput("List books")]), response, _result()]

        assert convert_messages(events, PydanticSerializer()) == [
            {"role": "user", "content": [{"text": "List books"}]},
            {
                "role": "assistant",
                "content": [
                    *({"text": part} for part in parts),
                    {"toolUse": {"toolUseId": "tc_1", "name": "list_items", "input": {"category": "books"}}},
                ],
            },
            {"role": "user", "content": [{"toolResult": {"toolUseId": "tc_1", "content": [{"text": "ok"}]}}]},
        ]

    @pytest.mark.parametrize("arguments", ["", None, '{"category": ', "[]"])
    def test_missing_or_invalid_arguments_replay_as_empty_dict(self, arguments: str | None) -> None:
        # Stored histories can contain null even though new calls require a string.
        call = ToolCallEvent.from_dict({"id": "tc_1", "name": "list_items", "arguments": arguments})
        response = ModelResponse(tool_calls=ToolCallsEvent([call]))

        assert convert_messages([response, _result()], PydanticSerializer()) == [
            {"role": "user", "content": [{"text": "Please continue."}]},
            {"role": "assistant", "content": [{"toolUse": {"toolUseId": "tc_1", "name": "list_items", "input": {}}}]},
            {"role": "user", "content": [{"toolResult": {"toolUseId": "tc_1", "content": [{"text": "ok"}]}}]},
        ]


def test_error_result_sets_status() -> None:
    error = ToolErrorEvent(parent_id="tc_1", name="list_items", error=ValueError("boom"), result=ToolResult("boom"))
    result = convert_messages([_response(), ToolResultsEvent([error])], PydanticSerializer())

    assert result[-1] == {
        "role": "user",
        "content": [{"toolResult": {"toolUseId": "tc_1", "content": [{"text": "boom"}], "status": "error"}}],
    }


class TestRoleAlternation:
    def test_consecutive_user_messages_are_merged(self) -> None:
        events = [ModelRequest([TextInput("first")]), ModelRequest([TextInput("second")])]
        assert convert_messages(events, PydanticSerializer()) == [
            {"role": "user", "content": [{"text": "first"}, {"text": "second"}]}
        ]

    def test_tool_result_and_request_share_a_user_turn(self) -> None:
        events = [
            ModelRequest([TextInput("what do we have?")]),
            _response(),
            _result("apple"),
            ModelRequest([TextInput("now summarize")]),
        ]
        assert convert_messages(events, PydanticSerializer()) == [
            {"role": "user", "content": [{"text": "what do we have?"}]},
            {"role": "assistant", "content": [{"toolUse": {"toolUseId": "tc_1", "name": "list_items", "input": {}}}]},
            {
                "role": "user",
                "content": [
                    {"toolResult": {"toolUseId": "tc_1", "content": [{"text": "apple"}]}},
                    {"text": "now summarize"},
                ],
            },
        ]

    def test_assistant_first_history_gets_user_filler(self) -> None:
        events = [ModelResponse(message=ModelMessage("continuing from before"))]
        assert convert_messages(events, PydanticSerializer()) == [
            {"role": "user", "content": [{"text": "Please continue."}]},
            {"role": "assistant", "content": [{"text": "continuing from before"}]},
        ]


class TestOrphanFiltering:
    @pytest.mark.parametrize("stale_result", [False, True])
    def test_unmatched_tool_calls_and_results_are_dropped(self, stale_result: bool) -> None:
        events: list[BaseEvent] = [ModelRequest([TextInput("question")]), _response(text="thinking")]
        if stale_result:
            events.append(
                ToolResultsEvent([ToolResultEvent(parent_id="tc_unknown", name="other", result=ToolResult("stale"))])
            )

        assert convert_messages(events, PydanticSerializer()) == [
            {"role": "user", "content": [{"text": "question"}]},
            {"role": "assistant", "content": [{"text": "thinking"}]},
        ]

    def test_compacted_history_drops_unmatched_tool_results(self) -> None:
        events = [
            ToolCallEvent(id="tc_lost", name="remember", arguments="{}"),
            ToolResultEvent(parent_id="tc_lost", name="remember", result=ToolResult("stored")),
            ToolResultsEvent([ToolResultEvent(parent_id="tc_lost", name="remember", result=ToolResult("stored"))]),
            ModelResponse(message=ModelMessage("noted")),
            ModelRequest([TextInput("next question")]),
        ]
        assert convert_messages(events, PydanticSerializer()) == [
            {"role": "user", "content": [{"text": "Please continue."}]},
            {"role": "assistant", "content": [{"text": "noted"}]},
            {"role": "user", "content": [{"text": "next question"}]},
        ]

    def test_loose_tool_result_event_fallback(self) -> None:
        events = [_response(), ToolResultEvent(parent_id="tc_1", name="list_items", result=ToolResult("ok"))]
        result = convert_messages(events, PydanticSerializer())

        assert result[-1] == {
            "role": "user",
            "content": [{"toolResult": {"toolUseId": "tc_1", "content": [{"text": "ok"}]}}],
        }


def test_compaction_summary_renders_as_user_turn() -> None:
    summary = CompactionSummary(summary="Looked up Paris and Tokyo.", event_count=6)

    assert convert_messages([summary], PydanticSerializer()) == [
        {"role": "user", "content": [{"text": "[Summary of earlier conversation]\nLooked up Paris and Tokyo."}]}
    ]


def test_final_tool_history_replays_each_result_once(final_turn_history: list[BaseEvent]) -> None:
    """A ``final=True`` turn replays both results of its batch exactly once."""
    assert convert_messages(final_turn_history, PydanticSerializer()) == [
        {"role": "user", "content": [{"text": "first turn"}]},
        {
            "role": "assistant",
            "content": [
                {"toolUse": {"toolUseId": "final-call", "name": "finish", "input": {}}},
                {"toolUse": {"toolUseId": "lookup-call", "name": "lookup", "input": {}}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"toolResult": {"toolUseId": "final-call", "content": [{"text": "sent"}]}},
                {"toolResult": {"toolUseId": "lookup-call", "content": [{"text": "lookup result"}]}},
            ],
        },
        {"role": "assistant", "content": [{"text": "sent"}]},
        {"role": "user", "content": [{"text": "second turn"}]},
        {"role": "assistant", "content": [{"text": "second reply"}]},
    ]
