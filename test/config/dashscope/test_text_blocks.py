# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context
from ag2.events import (
    BaseEvent,
    ModelMessage,
    ModelMessageChunk,
    ModelReasoning,
    ModelResponse,
    MultipartModelMessage,
    Usage,
)
from test.config.dashscope._helpers import ask, payload, serve


@pytest.mark.asyncio
class TestTextBlocks:
    @pytest.mark.parametrize(
        ("content", "expected", "expected_events"),
        [
            pytest.param(
                [{"text": "First paragraph."}, {"image": "image.png"}, {"text": ""}, {"text": "\n\nSecond paragraph."}],
                MultipartModelMessage(["First paragraph.", "\n\nSecond paragraph."]),
                [ModelMessageChunk("First paragraph."), ModelMessageChunk("\n\nSecond paragraph.")],
                id="multiple-text-blocks",
            ),
            pytest.param(
                [{"text": "One paragraph."}],
                MultipartModelMessage(["One paragraph."]),
                [ModelMessageChunk("One paragraph.")],
                id="single-block",
            ),
            pytest.param("Plain reply.", ModelMessage("Plain reply."), [ModelMessage("Plain reply.")], id="plain-text"),
            pytest.param("", None, [], id="empty-string"),
            pytest.param([], None, [], id="empty-list"),
            pytest.param([{"text": ""}, {"image": "image.png"}], None, [], id="no-nonempty-text"),
        ],
    )
    async def test_non_streaming_text_blocks(
        self,
        content: str | list[dict[str, str]],
        expected: "ModelMessage | MultipartModelMessage | None",
        expected_events: list[ModelMessage | ModelMessageChunk],
        context: Context,
        events: list[BaseEvent],
    ) -> None:
        async with serve(payload(content, reasoning_content="Considering.")) as server:
            response = await ask(server.config(), context)

        assert events == [ModelReasoning("Considering."), *expected_events]
        assert response.message == expected
        assert response.content == ("".join(event.content for event in expected_events) or None)

    async def test_streaming_text_blocks(self, context: Context, events: list[BaseEvent]) -> None:
        async with serve(
            payload("", reasoning_content="Considering.", finish_reason=None),
            payload(
                [{"text": "First paragraph."}, {"image": "image.png"}, {"text": ""}, {"text": "\n\nSecond "}],
                finish_reason=None,
                usage={"input_tokens": 10, "output_tokens": 4},
            ),
            payload([{"text": "paragraph"}], finish_reason=None),
            payload(".", usage={"input_tokens": 10, "output_tokens": 6}),
            streaming=True,
        ) as server:
            response = await ask(server.config(), context)

        assert events == [
            ModelReasoning("Considering."),
            ModelMessageChunk("First paragraph."),
            ModelMessageChunk("\n\nSecond "),
            ModelMessageChunk("paragraph"),
            ModelMessageChunk("."),
            ModelMessage("First paragraph.\n\nSecond paragraph."),
        ]
        assert response == ModelResponse(
            ModelMessage("First paragraph.\n\nSecond paragraph."),
            usage=Usage(prompt_tokens=10, completion_tokens=6, total_tokens=16),
        )
        assert response.finish_reason == "stop"
