# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import TypeVar

import httpx2
from fast_depends.use import SerializerCls
from mistralai.client.models import (
    ChatCompletionChoice,
    ChatCompletionResponse,
    CompletionChunk,
    CompletionResponseStreamChoice,
    PromptTokensDetails,
    UsageInfo,
)

from ag2 import Context, MemoryStream
from ag2.config import MistralConfig
from ag2.events import BaseEvent, ModelRequest, ModelResponse, TextInput
from ag2.response import ResponseProto
from ag2.tools.schemas import ToolSchema

T = TypeVar("T")


@dataclass
class Exchange:
    requests: list[httpx2.Request] = field(default_factory=list)
    responses: list[httpx2.Response | httpx2.RequestError] = field(default_factory=list)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        response = self.responses.pop(0)
        if isinstance(response, httpx2.RequestError):
            raise response
        return response


def usage() -> UsageInfo:
    return UsageInfo(
        prompt_tokens=10,
        completion_tokens=8,
        total_tokens=18,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=4),
    )


def completion(*choices: ChatCompletionChoice) -> httpx2.Response:
    response = ChatCompletionResponse(
        id="chat-1", object="chat.completion", model="mistral-resolved", created=1, choices=list(choices), usage=usage()
    )
    return httpx2.Response(200, json=response.model_dump(by_alias=True))


def stream(*choices: CompletionResponseStreamChoice, model: str = "mistral-resolved") -> httpx2.Response:
    chunks = [CompletionChunk(id="chat-1", model=model, choices=[choice]) for choice in choices]
    chunks.append(CompletionChunk(id="chat-1", model=model, choices=[], usage=usage()))
    body = "".join(f"data: {chunk.model_dump_json(by_alias=True)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})


async def complete(
    config: MistralConfig,
    context: Context,
    *,
    tools: Iterable[ToolSchema] = (),
    response_schema: ResponseProto[T] | None = None,
) -> tuple[ModelResponse, list[BaseEvent]]:
    events = MemoryStream(persist_all=True)
    assert SerializerCls is not None
    response = await config.create()(
        messages=[ModelRequest([TextInput("hello")])],
        context=replace(context, stream=events),
        tools=tools,
        response_schema=response_schema,
        serializer=SerializerCls,
    )
    return response, list(await events.history.get_events())
