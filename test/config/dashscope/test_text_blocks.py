# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncIterator
from functools import partial
from typing import cast
from unittest.mock import AsyncMock, patch

import pytest
from dashscope import AioMultiModalConversation
from dashscope.api_entities.dashscope_response import DashScopeAPIResponse, MultiModalConversationResponse
from fast_depends.pydantic import PydanticSerializer

from ag2 import Context, MemoryStream
from ag2.config import DashScopeConfig
from ag2.events import BaseEvent, ModelMessage, ModelMessageChunk, ModelRequest, MultipartModelMessage


def _response(content: str | list[dict[str, str]]) -> MultiModalConversationResponse:
    return cast(
        MultiModalConversationResponse,
        MultiModalConversationResponse.from_api_response(
            DashScopeAPIResponse(
                status_code=200,
                request_id="offline",
                code="",
                message="",
                output={"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}]},
                usage={"input_tokens": 10, "output_tokens": 6, "total_tokens": 16},
            ),
        ),
    )


async def _stream_response() -> AsyncIterator[MultiModalConversationResponse]:
    yield _response([{"text": "First paragraph."}, {"text": "\n\nSecond "}])
    yield _response([{"text": "paragraph."}])


async def _record_event(events: list[BaseEvent], event: BaseEvent) -> None:
    events.append(event)


@pytest.fixture
def captured_context() -> tuple[Context, list[BaseEvent]]:
    stream = MemoryStream()
    events: list[BaseEvent] = []
    stream.subscribe(partial(_record_event, events))
    return Context(stream=stream), events


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "expected", "expected_events"),
    [
        pytest.param(
            [{"text": "First paragraph."}, {"image": "image.png"}, {"text": ""}, {"text": "\n\nSecond paragraph."}],
            "First paragraph.\n\nSecond paragraph.",
            [ModelMessageChunk("First paragraph."), ModelMessageChunk("\n\nSecond paragraph.")],
            id="multiple-text-blocks",
        ),
        pytest.param(
            [{"text": "One paragraph."}], "One paragraph.", [ModelMessageChunk("One paragraph.")], id="single-block"
        ),
        pytest.param("Plain reply.", "Plain reply.", [ModelMessage("Plain reply.")], id="plain-text"),
        pytest.param("", None, [], id="empty-string"),
        pytest.param([], None, [], id="empty-list"),
        pytest.param([{"text": ""}, {"image": "image.png"}], None, [], id="no-nonempty-text"),
    ],
)
async def test_non_streaming_text_blocks(
    content: str | list[dict[str, str]],
    expected: str | None,
    expected_events: list[ModelMessage | ModelMessageChunk],
    captured_context: tuple[Context, list[BaseEvent]],
) -> None:
    context, events = captured_context
    client = DashScopeConfig(model="qwen-vl-max", api_key="offline").create()

    with patch.object(AioMultiModalConversation, "call", AsyncMock(return_value=_response(content))):
        response = await client(
            [ModelRequest.ensure_request(["Describe"])],
            context,
            tools=(),
            response_schema=None,
            serializer=PydanticSerializer(),
        )

    assert events == expected_events
    assert response.content == expected
    if isinstance(content, list) and expected is not None:
        assert response.message == MultipartModelMessage([event.content for event in expected_events])


@pytest.mark.asyncio
async def test_streaming_text_blocks(captured_context: tuple[Context, list[BaseEvent]]) -> None:
    context, events = captured_context
    client = DashScopeConfig(model="qwen-vl-max", api_key="offline", streaming=True).create()

    with patch.object(AioMultiModalConversation, "call", AsyncMock(return_value=_stream_response())):
        response = await client(
            [ModelRequest.ensure_request(["Describe"])],
            context,
            tools=(),
            response_schema=None,
            serializer=PydanticSerializer(),
        )

    assert events == [
        ModelMessageChunk("First paragraph."),
        ModelMessageChunk("\n\nSecond "),
        ModelMessageChunk("paragraph."),
        ModelMessage("First paragraph.\n\nSecond paragraph."),
    ]
    assert response.content == "First paragraph.\n\nSecond paragraph."
