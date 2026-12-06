# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Preserve Anthropic tool caller and toolset metadata in the normalized response."""

import httpx2
import pytest
from anthropic.types import DirectCaller, Message, ToolUseBlock, Usage

from ag2 import Context
from test.config.anthropic._helpers import call_with_mocked_response, stream_response


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("with_metadata", [False, True], ids=["plain", "with-metadata"])
async def test_tool_use_keeps_caller_and_toolset_name(context: Context, streaming: bool, with_metadata: bool) -> None:
    block = ToolUseBlock(
        type="tool_use",
        id="toolu_1",
        name="navigate",
        input={"url": "https://example.com"},
        caller=DirectCaller(type="direct") if with_metadata else None,
        toolset_name="browser" if with_metadata else None,
    )
    message = Message(
        id="msg_1",
        type="message",
        role="assistant",
        model="claude-sonnet-5",
        content=[block],
        usage=Usage(input_tokens=1, output_tokens=1),
        stop_reason="tool_use",
    )
    reply = stream_response(message) if streaming else httpx2.Response(200, json=message.model_dump(mode="json"))
    response = await call_with_mocked_response(reply, context, streaming=streaming)
    [call] = response.tool_calls.calls

    assert call.vendor_metadata == ({"caller": {"type": "direct"}, "toolset_name": "browser"} if with_metadata else {})
