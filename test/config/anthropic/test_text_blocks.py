# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Anthropic's text parts survive normalization in both wire modes."""

import httpx2
import pytest
from anthropic.types import Message, TextBlock, Usage

from ag2 import Context
from ag2.events import ModelMessage, MultipartModelMessage
from test.config.anthropic._helpers import call_with_mocked_response, stream_response


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize(
    "parts",
    [["Reykjavík."], ["The capital of Iceland is Reykjavík.", " ", "It sits on Faxa Bay."]],
    ids=["single", "multipart"],
)
async def test_no_text_the_provider_sent_is_lost(context: Context, streaming: bool, parts: list[str]) -> None:
    message = Message(
        id="msg_1",
        type="message",
        role="assistant",
        model="claude-sonnet-5",
        content=[TextBlock(text=part, type="text") for part in parts],
        usage=Usage(input_tokens=10, output_tokens=20),
        stop_reason="end_turn",
    )
    reply = stream_response(message) if streaming else httpx2.Response(200, json=message.model_dump(mode="json"))
    response = await call_with_mocked_response(reply, context, streaming=streaming)

    assert response.content == "".join(parts)
    if len(parts) == 1:
        assert isinstance(response.message, ModelMessage)
    else:
        assert isinstance(response.message, MultipartModelMessage)
        assert response.message.parts == parts
