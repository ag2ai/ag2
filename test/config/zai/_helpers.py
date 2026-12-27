# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import dataclass, field
from typing import TypeVar

import httpx
from fast_depends.use import SerializerCls
from zai.types.chat.chat_completion import Completion, CompletionChoice, CompletionMessage, CompletionUsage

from ag2 import Context
from ag2.config import ZAIConfig
from ag2.events import ModelRequest, ModelResponse, TextInput
from ag2.response import ResponseProto

T = TypeVar("T")


@dataclass
class Exchange:
    requests: list[httpx.Request] = field(default_factory=list)
    responses: list[httpx.Response] = field(default_factory=list)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responses.pop(0)


def completion(message: CompletionMessage | None = None, *, finish_reason: str = "stop") -> httpx.Response:
    response = Completion(
        choices=[
            CompletionChoice(
                index=0,
                finish_reason=finish_reason,
                message=message or CompletionMessage(role="assistant", content="ok"),
            )
        ],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    return httpx.Response(200, json=response.model_dump())


def stream(*chunks: dict[str, object]) -> httpx.Response:
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


def delta(*, finish_reason: str | None = None, **fields: object) -> dict[str, object]:
    return {"choices": [{"index": 0, "delta": fields, "finish_reason": finish_reason}]}


async def complete(
    config: ZAIConfig, context: Context, *, response_schema: ResponseProto[T] | None = None
) -> ModelResponse:
    assert SerializerCls is not None
    return await config.create()(
        messages=[ModelRequest([TextInput("hello")])],
        context=context,
        tools=[],
        response_schema=response_schema,
        serializer=SerializerCls,
    )
