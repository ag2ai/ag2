# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Sequence
from typing import Literal

import httpx2
from anthropic import OpenTelemetryClientOption
from anthropic.types import (
    ContentBlock,
    InputJSONDelta,
    Message,
    MessageDeltaUsage,
    RawContentBlockDelta,
    RawContentBlockDeltaEvent,
    RawContentBlockStartEvent,
    RawContentBlockStopEvent,
    RawMessageDeltaEvent,
    RawMessageStartEvent,
    RawMessageStopEvent,
    RawMessageStreamEvent,
    ServerToolUseBlock,
    SignatureDelta,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ThinkingDelta,
    ToolUseBlock,
)
from anthropic.types.raw_message_delta_event import Delta
from fast_depends.use import SerializerCls

from ag2 import Context, MemoryStream
from ag2.config.anthropic import AnthropicConfig
from ag2.events import BaseEvent, ModelResponse


async def call_with_mocked_response(
    response: httpx2.Response,
    context: Context,
    *,
    streaming: bool,
    open_telemetry: OpenTelemetryClientOption = None,
) -> ModelResponse:
    assert SerializerCls is not None
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: response)) as http_client:
        client = AnthropicConfig(
            model="claude-sonnet-5",
            api_key="test",
            streaming=streaming,
            http_client=http_client,
            prompt_caching=False,
            max_retries=0,
            open_telemetry=open_telemetry,
        ).create()
        return await client(messages=[], context=context, response_schema=None, serializer=SerializerCls, tools=[])


async def call_with_json_blocks(
    blocks: Sequence[ContentBlock | dict[str, object]],
) -> tuple[ModelResponse, list[BaseEvent]]:
    context = Context(stream=MemoryStream())
    reply = httpx2.Response(
        200,
        json={
            "id": "m1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [block if isinstance(block, dict) else block.model_dump(mode="json") for block in blocks],
            "usage": {"input_tokens": 10, "output_tokens": 20},
            "stop_reason": "end_turn",
        },
    )
    response = await call_with_mocked_response(reply, context, streaming=False)
    return response, list(await context.stream.history.get_events())


def stream_response(
    message: Message,
    *,
    interruption: Literal["error", "eof"] | None = None,
    input_deltas: dict[int, list[str]] | None = None,
    text_in_start: bool = False,
) -> httpx2.Response:
    events: list[RawMessageStreamEvent] = [
        RawMessageStartEvent(
            type="message_start", message=message.model_copy(update={"content": [], "stop_reason": None})
        )
    ]
    for index, block in enumerate(message.content):
        start = block
        deltas: list[RawContentBlockDelta] = []
        if isinstance(block, ThinkingBlock):
            start = ThinkingBlock(type="thinking", thinking="", signature="")
            deltas = [
                ThinkingDelta(type="thinking_delta", thinking=block.thinking[:5]),
                ThinkingDelta(type="thinking_delta", thinking=block.thinking[5:]),
                SignatureDelta(type="signature_delta", signature=block.signature),
            ]
        elif isinstance(block, (ToolUseBlock, ServerToolUseBlock)):
            start = block.model_copy(update={"input": {}})
            fragments = (
                input_deltas[index] if input_deltas is not None and index in input_deltas else [json.dumps(block.input)]
            )
            deltas = [InputJSONDelta(type="input_json_delta", partial_json=fragment) for fragment in fragments]
        elif isinstance(block, TextBlock) and not text_in_start:
            start = block.model_copy(update={"text": ""})
            deltas = [TextDelta(type="text_delta", text=block.text)]
        events.append(RawContentBlockStartEvent(type="content_block_start", index=index, content_block=start))
        events.extend(
            RawContentBlockDeltaEvent(type="content_block_delta", index=index, delta=delta) for delta in deltas
        )
        events.append(RawContentBlockStopEvent(type="content_block_stop", index=index))
    events.extend([
        RawMessageDeltaEvent(
            type="message_delta",
            delta=Delta(stop_reason=message.stop_reason, stop_sequence=None),
            usage=MessageDeltaUsage(output_tokens=message.usage.output_tokens),
        ),
        RawMessageStopEvent(type="message_stop"),
    ])
    body = "".join(f"event: {event.type}\ndata: {event.model_dump_json(exclude_unset=True)}\n\n" for event in events)
    if interruption == "eof":
        body = body.split("event: message_stop", 1)[0]
    elif interruption == "error":
        body = body.split("event: message_delta", 1)[0]
        body += 'event: error\ndata: {"type":"error","error":{"type":"api_error","message":"Interrupted"}}\n\n'
    return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})
