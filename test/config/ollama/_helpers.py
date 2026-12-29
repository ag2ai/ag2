# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import TypeVar

import httpx
from fast_depends.pydantic import PydanticSerializer
from ollama import ChatResponse, Message

from ag2 import Context, MemoryStream
from ag2.config import OllamaConfig
from ag2.events import BaseEvent, ModelRequest, ModelResponse, TextInput
from ag2.response import ResponseProto
from ag2.tools.schemas import ToolSchema

T = TypeVar("T")


def make_call(name: str, **arguments: object) -> Message.ToolCall:
    return Message.ToolCall(function=Message.ToolCall.Function(name=name, arguments=arguments))


def make_chunk(
    *,
    content: str = "",
    thinking: str | None = None,
    tool_calls: Sequence[Message.ToolCall] = (),
    done: bool = False,
) -> ChatResponse:
    return ChatResponse(
        model="resolved-model",
        message=Message(role="assistant", content=content, thinking=thinking, tool_calls=tool_calls or None),
        done=done,
        done_reason="stop" if done else None,
        prompt_eval_count=4 if done else None,
        eval_count=6 if done else None,
    )


@dataclass
class FakeOllama:
    chunks: list[ChatResponse]
    requests: list[httpx.Request] = field(default_factory=list)

    @property
    def request(self) -> httpx.Request:
        [request] = self.requests
        return request

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if json.loads(request.content)["stream"]:
            body = "".join(chunk.model_dump_json(exclude_none=True) + "\n" for chunk in self.chunks)
            return httpx.Response(200, headers={"content-type": "application/x-ndjson"}, text=body)
        [reply] = self.chunks
        return httpx.Response(200, json=reply.model_dump(exclude_none=True))


async def ask(
    config: OllamaConfig,
    context: Context,
    *,
    messages: Sequence[BaseEvent] | None = None,
    tools: Iterable[ToolSchema] = (),
    response_schema: ResponseProto[T] | None = None,
) -> tuple[ModelResponse, list[BaseEvent]]:
    """Capture transient reasoning and chunk events as well as the complete reply."""
    stream = MemoryStream(persist_all=True)
    response = await config.create()(
        messages=messages if messages is not None else [ModelRequest([TextInput("hello")])],
        context=replace(context, stream=stream),
        tools=tools,
        response_schema=response_schema,
        serializer=PydanticSerializer(),
    )
    return response, list(await stream.history.get_events())
