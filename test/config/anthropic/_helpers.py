# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Literal, TypeVar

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
    Usage,
)
from anthropic.types.raw_message_delta_event import Delta
from fast_depends.pydantic import PydanticSerializer

from ag2 import Context
from ag2.config.anthropic import AnthropicClient, AnthropicConfig
from ag2.events import BaseEvent, ModelRequest, ModelResponse, TextInput
from ag2.response import ResponseProto
from ag2.tools.schemas import ToolSchema


@dataclass
class MessagesAPI:
    """Record actual SDK requests and serve queued messages as JSON or SSE."""

    requests: list[httpx2.Request] = field(default_factory=list)
    replies: deque[Message] = field(default_factory=deque)

    @property
    def request(self) -> httpx2.Request:
        [request] = self.requests
        return request

    @property
    def body(self) -> dict[str, object]:
        data: dict[str, object] = json.loads(self.request.content)
        return data

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        body: dict[str, object] = json.loads(request.content)
        message = (
            self.replies.popleft()
            if self.replies
            else Message(
                id="msg_1",
                type="message",
                role="assistant",
                model="claude-haiku-4-5",
                content=[TextBlock(type="text", text="ok")],
                stop_reason="end_turn",
                usage=Usage(input_tokens=1, output_tokens=1),
            )
        )
        if body.get("stream") is True:
            return stream_response(message)
        return httpx2.Response(200, json=message.model_dump(mode="json", exclude_unset=True))


T = TypeVar("T")


class Events(list[T]):
    async def record(self, event: T) -> None:
        self.append(event)


async def send(
    client: AnthropicClient,
    context: Context,
    *,
    tools: Sequence[ToolSchema] = (),
    messages: Sequence[BaseEvent] | None = None,
    response_schema: ResponseProto[T] | None = None,
) -> ModelResponse:
    return await client(
        messages=messages if messages is not None else [ModelRequest([TextInput("hi")])],
        context=context,
        response_schema=response_schema,
        serializer=PydanticSerializer(),
        tools=tools,
    )


def _respond(response: httpx2.Response, _request: httpx2.Request) -> httpx2.Response:
    return response


async def call_with_mocked_response(
    response: httpx2.Response,
    context: Context,
    *,
    streaming: bool,
    open_telemetry: OpenTelemetryClientOption = None,
) -> ModelResponse:
    transport = httpx2.MockTransport(partial(_respond, response))
    async with httpx2.AsyncClient(transport=transport) as http_client:
        client = AnthropicConfig(
            model="claude-sonnet-5",
            api_key="test",
            streaming=streaming,
            http_client=http_client,
            prompt_caching=False,
            max_retries=0,
            open_telemetry=open_telemetry,
        ).create()
        return await send(client, context)


async def call_with_json_blocks(
    context: Context,
    blocks: Sequence[ContentBlock | dict[str, object]],
) -> tuple[ModelResponse, list[BaseEvent]]:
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
    initial_usage = message.usage.model_copy(update={"output_tokens": 1, "output_tokens_details": None})
    events: list[RawMessageStreamEvent] = [
        RawMessageStartEvent(
            type="message_start",
            message=message.model_copy(update={"content": [], "stop_reason": None, "usage": initial_usage}),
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
            usage=MessageDeltaUsage(
                output_tokens=message.usage.output_tokens, output_tokens_details=message.usage.output_tokens_details
            ),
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
