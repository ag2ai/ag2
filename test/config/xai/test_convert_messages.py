# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from fast_depends.pydantic import PydanticSerializer
from xai_sdk.chat import Response as XAIResponse
from xai_sdk.chat import assistant, file, image, system, tool_result, user
from xai_sdk.proto import chat_pb2

from ag2 import Context, ToolResult
from ag2.compact import CompactionSummary
from ag2.config.xai import XAIAssistantEvent
from ag2.config.xai.mappers import convert_messages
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
    UrlInput,
    VideoInput,
)
from ag2.exceptions import ToolNotFoundError, UnsupportedInputError
from ag2.policies import ConversationPolicy, SlidingWindowPolicy

from ._helpers import completion


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [([], []), (["", ""], []), (["be helpful", "", "be terse"], [system("be helpful\nbe terse")])],
)
def test_system_prompt(prompt: list[str], expected: list[chat_pb2.Message]) -> None:
    assert convert_messages(prompt, [], PydanticSerializer()) == expected


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        pytest.param([TextInput("hello")], user("hello"), id="text"),
        pytest.param([TextInput("hi"), TextInput("there")], user("hi", "there"), id="multiple-text"),
        pytest.param([DataInput({"key": "value"})], user('{"key":"value"}'), id="data"),
        pytest.param(
            [ImageInput(url="https://example.com/image.png")],
            user(image("https://example.com/image.png")),
            id="image-url",
        ),
        pytest.param(
            [
                TextInput("describe"),
                UrlInput("https://example.com/a.png", kind=BinaryType.IMAGE, metadata={"detail": "low"}),
            ],
            user("describe", image("https://example.com/a.png", detail="low")),
            id="interleaved-image-detail",
        ),
        pytest.param(
            [ImageInput(data=b"\x89PNG\r\n", media_type="image/png")],
            user(image("data:image/png;base64,iVBORw0K")),
            id="base64-image",
        ),
        pytest.param(
            [DocumentInput(data=b"%PDF", media_type="application/pdf")],
            user(file(data=b"%PDF", filename="file.pdf", mime_type="application/pdf")),
            id="inferred-filename",
        ),
        pytest.param(
            [BinaryInput(b"abc", media_type="text/plain", vendor_metadata={"filename": "notes.txt"})],
            user(file(data=b"abc", filename="notes.txt", mime_type="text/plain")),
            id="explicit-filename",
        ),
        pytest.param(
            [UrlInput("https://example.com/a.pdf", kind=BinaryType.DOCUMENT, metadata={"filename": "report.pdf"})],
            user(file(url="https://example.com/a.pdf", filename="report.pdf")),
            id="document-url",
        ),
        pytest.param([FileIdInput("file-abc", filename="ignored.txt")], user(file(file_id="file-abc")), id="file-id"),
    ],
)
def test_user_content(parts: list[Input], expected: chat_pb2.Message) -> None:
    assert convert_messages([], [ModelRequest(parts)], PydanticSerializer()) == [expected]


@pytest.mark.parametrize(
    ("part", "kind"),
    [
        (BinaryInput(b"\x00", media_type="audio/wav", kind=BinaryType.AUDIO), "BinaryInput(audio)"),
        (VideoInput(url="https://example.com/clip.mp4"), "UrlInput(video)"),
        (AudioInput(url="https://example.com/a.wav"), "UrlInput(audio)"),
        (Input(), "Input"),
    ],
)
def test_unsupported_user_content(part: Input, kind: str) -> None:
    with pytest.raises(UnsupportedInputError, match="xai") as exc:
        convert_messages([], [ModelRequest([part])], PydanticSerializer())
    assert f"`{kind}`" in str(exc.value)


class TestToolResult:
    @pytest.mark.parametrize(
        ("result", "payload"),
        [
            (ToolResult("ok"), "ok"),
            (ToolResult(DataInput({"n": 2})), '{"n":2}'),
            (ToolResult("first", "second"), '["first", "second"]'),
            (ToolResult("résumé", DataInput([1, 2])), '["résumé", "[1,2]"]'),
        ],
    )
    def test_preserves_part_boundaries_and_call_id(self, result: ToolResult, payload: str) -> None:
        event = ToolResultsEvent([ToolResultEvent(parent_id="tc_1", name="t", result=result)])

        assert convert_messages([], [event], PydanticSerializer()) == [tool_result(payload, tool_call_id="tc_1")]

    @pytest.mark.parametrize(
        "part", [ImageInput(url="https://x/img.png"), ImageInput(data=b"png", media_type="image/png")]
    )
    def test_non_text_result_unsupported(self, part: Input) -> None:
        event = ToolResultsEvent([ToolResultEvent(parent_id="tc_1", name="t", result=ToolResult(part))])

        with pytest.raises(UnsupportedInputError, match=f"tool_result/{type(part).__name__}.*xai"):
            convert_messages([], [event], PydanticSerializer())

    def test_hallucinated_tool_call_maps_with_error_text(self) -> None:
        call = ToolCallEvent(id="tc_1", name="ghost_tool")
        event = ToolResultsEvent([ToolNotFoundEvent.from_call(call, ToolNotFoundError("ghost_tool"))])

        assert convert_messages([], [event], PydanticSerializer()) == [
            tool_result("ag2.exceptions.ToolNotFoundError: Tool `ghost_tool` not found\n", tool_call_id="tc_1")
        ]


@pytest.mark.parametrize("with_companion", [False, True])
def test_assistant_event_replays_native_response_once(with_companion: bool) -> None:
    proto = completion("Hello", reasoning="thought")
    events: list[BaseEvent] = [
        ModelRequest([TextInput("first")]),
        XAIAssistantEvent(proto_bytes=proto.SerializeToString()),
    ]
    if with_companion:
        events.append(ModelResponse(ModelMessage("Hello")))
    events.append(ModelRequest([TextInput("second")]))

    [first, replay, second] = convert_messages([], events, PydanticSerializer())

    assert (first, second) == (user("first"), user("second"))
    assert isinstance(replay, XAIResponse)
    assert replay.proto == proto


def test_orphan_model_response_falls_back_to_assistant_text() -> None:
    assert convert_messages([], [ModelResponse(ModelMessage("Hi"))], PydanticSerializer()) == [assistant("Hi")]


@pytest.mark.asyncio
class TestReplayPolicies:
    async def test_survives_conversation_policy(self, context: Context) -> None:
        proto = completion("Hello", reasoning="thought")
        event = XAIAssistantEvent(proto_bytes=proto.SerializeToString())
        events = [event, ModelResponse(ModelMessage("Hello"))]

        _, filtered = await ConversationPolicy().apply([], events, context)
        [replay] = convert_messages([], filtered, PydanticSerializer())

        assert isinstance(replay, XAIResponse)
        assert replay.proto == proto

    async def test_window_trim_never_orphans_tool_results(self, context: Context) -> None:
        # Dropping just the proto would orphan the result: the fallback cannot replay calls.
        call = ToolCallEvent(id="tc_1", name="multiply")
        proto = completion(
            tool_calls=[
                chat_pb2.ToolCall(
                    id=call.id,
                    type=chat_pb2.TOOL_CALL_TYPE_CLIENT_SIDE_TOOL,
                    function=chat_pb2.FunctionCall(name=call.name, arguments=call.arguments),
                )
            ]
        )
        events = [
            XAIAssistantEvent(proto_bytes=proto.SerializeToString()),
            ModelResponse(tool_calls=ToolCallsEvent([call])),
            ToolResultsEvent([ToolResultEvent.from_call(call, ToolResult("ok"))]),
            ModelRequest([TextInput("next")]),
        ]

        _, trimmed = await SlidingWindowPolicy(max_events=3).apply([], events, context)

        assert convert_messages([], trimmed, PydanticSerializer()) == [user("next")]


def test_compaction_summary_renders_as_user_turn() -> None:
    summary = CompactionSummary(summary="Looked up Paris and Tokyo.", event_count=6)

    assert convert_messages([], [summary], PydanticSerializer()) == [
        user("[Summary of earlier conversation]\nLooked up Paris and Tokyo.")
    ]


def test_final_tool_history_replays_each_result_once(final_turn_history: list[BaseEvent]) -> None:
    assert convert_messages([], final_turn_history, PydanticSerializer()) == [
        user("first turn"),
        tool_result("sent", tool_call_id="final-call"),
        tool_result("lookup result", tool_call_id="lookup-call"),
        assistant("sent"),
        user("second turn"),
        assistant("second reply"),
    ]
