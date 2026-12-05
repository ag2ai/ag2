# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Check events emitted from Anthropic's real SSE parser with a mocked HTTP response."""

import httpx2
import pytest
from anthropic.types import (
    ContainerUploadBlock,
    ContentBlock,
    Message,
    RedactedThinkingBlock,
    ServerToolUseBlock,
    TextBlock,
    Usage,
)
from fast_depends.use import SerializerCls

from ag2 import Context
from ag2.config.anthropic.events import (
    AnthropicContainerUploadEvent,
    AnthropicRedactedThinkingEvent,
    AnthropicServerToolCallEvent,
)
from ag2.config.anthropic.mappers import convert_messages
from ag2.events import ModelResponse
from ag2.knowledge import EventLogWriter, MemoryKnowledgeStore
from test.config.anthropic._helpers import call_with_mocked_response, stream_response


def _message(block: ContentBlock) -> Message:
    return Message(
        id="msg_1",
        type="message",
        role="assistant",
        model="claude-sonnet-5",
        content=[block],
        usage=Usage(input_tokens=1, output_tokens=1),
        stop_reason="end_turn",
    )


@pytest.mark.asyncio
async def test_server_tool_use_input_is_accumulated(context: Context) -> None:
    block = ServerToolUseBlock(id="srvtoolu_1", name="web_search", input={}, type="server_tool_use")
    reply = stream_response(_message(block), input_deltas={0: ['{"query": "capital ', 'of Iceland"}']})
    await call_with_mocked_response(reply, context, streaming=True)

    [call] = [e for e in await context.stream.history.get_events() if isinstance(e, AnthropicServerToolCallEvent)]
    assert call.block.input == {"query": "capital of Iceland"}
    assert call.arguments == '{"query": "capital of Iceland"}'


@pytest.mark.asyncio
async def test_redacted_thinking_is_recorded(context: Context) -> None:
    block = RedactedThinkingBlock(data="EroBCkYIBBgCKkA...", type="redacted_thinking")
    await call_with_mocked_response(stream_response(_message(block)), context, streaming=True)

    assert AnthropicRedactedThinkingEvent(block=block) in await context.stream.history.get_events()


@pytest.mark.asyncio
async def test_container_upload_is_recorded(context: Context) -> None:
    block = ContainerUploadBlock(file_id="file_011CQ7", type="container_upload")
    await call_with_mocked_response(stream_response(_message(block)), context, streaming=True)

    [event] = [e for e in await context.stream.history.get_events() if isinstance(e, AnthropicContainerUploadEvent)]
    assert event.file_id == "file_011CQ7"


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", ["", ',"text":"Not assistant text"'], ids=["missing-text", "with-text"])
async def test_unrecognized_block_does_not_break_text_or_reload(
    context: Context, caplog: pytest.LogCaptureFixture, extra: str
) -> None:
    block = ContainerUploadBlock(file_id="file_011CQ7", type="container_upload")
    message = _message(block)
    message.content.extend([TextBlock(type="text", text="Part one. "), TextBlock(type="text", text="Part two.")])
    raw = stream_response(message).text.replace(
        '"type":"container_upload"', f'"type":"something_anthropic_adds_next"{extra}'
    )
    reply = httpx2.Response(200, text=raw, headers={"content-type": "text/event-stream"})
    with caplog.at_level("WARNING"):
        response = await call_with_mocked_response(reply, context, streaming=True)
    log = EventLogWriter(MemoryKnowledgeStore())
    await log.persist(context.stream.id, [response])
    [restored] = await log.load(context.stream.id)

    assert "something_anthropic_adds_next" in caplog.text
    assert isinstance(restored, ModelResponse)
    assert response.content == restored.content == "Part one. Part two."


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ['{"query": "capi', "[]", "null"], ids=["truncated", "array", "null"])
async def test_invalid_server_tool_input_does_not_fail_the_turn(
    context: Context, caplog: pytest.LogCaptureFixture, raw: str
) -> None:
    block = ServerToolUseBlock(id="srvtoolu_1", name="web_search", input={}, type="server_tool_use")
    reply = stream_response(_message(block), input_deltas={0: [raw]})
    with caplog.at_level("WARNING"):
        response = await call_with_mocked_response(reply, context, streaming=True)

    [call] = [e for e in await context.stream.history.get_events() if isinstance(e, AnthropicServerToolCallEvent)]
    assert call.block.input == {}
    assert "srvtoolu_1" in caplog.text
    log = EventLogWriter(MemoryKnowledgeStore())
    await log.persist(context.stream.id, [response])
    restored = await log.load(context.stream.id)
    assert SerializerCls is not None
    assert convert_messages(restored, SerializerCls) == [
        {
            "role": "assistant",
            "content": [{"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}}],
        }
    ]
