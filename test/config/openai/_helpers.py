# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Iterable, Mapping, Sequence
from typing import TypeVar

import httpx2
from fast_depends.pydantic import PydanticSerializer

from ag2 import Context
from ag2.config import OpenAICompletionsConfig, OpenAIResponsesConfig
from ag2.config.client import LLMClient
from ag2.events import BaseEvent, BuiltinToolCallEvent, BuiltinToolResultEvent, ModelRequest, ModelResponse, TextInput
from ag2.response import ResponseProto
from ag2.tools.schemas import ToolSchema

T = TypeVar("T")


class MockAPI:
    """One SDK HTTP response per request; unexpected extra calls fail the test."""

    def __init__(self, *replies: httpx2.Response) -> None:
        self.replies = replies
        self.requests: list[httpx2.Request] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.replies[len(self.requests) - 1]

    def client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle))

    @property
    def bodies(self) -> list[dict[str, object]]:
        return [json.loads(request.content) for request in self.requests]

    @property
    def body(self) -> dict[str, object]:
        [body] = self.bodies
        return body


def shell_call() -> dict[str, object]:
    return {
        "id": "sh_1",
        "type": "shell_call",
        "call_id": "call_1",
        "status": "completed",
        "action": {"commands": ["echo hi", "ls"], "timeout_ms": 1000},
    }


def shell_output(*, call_id: str = "call_1") -> dict[str, object]:
    return {
        "id": "sho_1",
        "type": "shell_call_output",
        "call_id": call_id,
        "status": "completed",
        "output": [{"stdout": "hi\n", "stderr": "warning\n", "outcome": {"type": "exit", "exit_code": 0}}],
    }


def decision_payload(*answers: Mapping[str, object], cached_tokens: int = 0) -> dict[str, object]:
    return {
        "model": "gpt-6-luna",
        "answers": list(answers),
        "usage": {
            "input_tokens": 30,
            "output_tokens": 0,
            "total_tokens": 30,
            "input_tokens_details": {"cached_tokens": cached_tokens, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


def message(text: str) -> dict[str, object]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def response(*output: Mapping[str, object], response_id: str = "resp_1", **extra: object) -> dict[str, object]:
    return {
        "id": response_id,
        "object": "response",
        "created_at": 0,
        "model": "gpt-5",
        "status": "completed",
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "output": list(output),
        "usage": {
            "input_tokens": 1,
            "output_tokens": 1,
            "total_tokens": 2,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
        **extra,
    }


def text_delta(text: str, sequence: int = 1) -> dict[str, object]:
    return {
        "type": "response.output_text.delta",
        "sequence_number": sequence,
        "item_id": "msg_1",
        "output_index": 0,
        "content_index": 0,
        "delta": text,
        "logprobs": [],
    }


def sse(events: Iterable[Mapping[str, object]]) -> httpx2.Response:
    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})


def config(*turns: Mapping[str, object]) -> OpenAIResponsesConfig:
    api = MockAPI(*(httpx2.Response(200, json=turn) for turn in turns))
    return OpenAIResponsesConfig(model="gpt-5", api_key="test", max_retries=0, http_client=api.client())


def streaming_config(events: Iterable[Mapping[str, object]]) -> OpenAIResponsesConfig:
    return OpenAIResponsesConfig(
        model="gpt-5", api_key="test", streaming=True, max_retries=0, http_client=MockAPI(sse(events)).client()
    )


async def ask_client(
    client: LLMClient,
    context: Context,
    *,
    tools: Iterable[ToolSchema] = (),
    messages: Sequence[BaseEvent] | None = None,
    response_schema: ResponseProto[T] | None = None,
) -> ModelResponse:
    return await client(
        messages=messages if messages is not None else [ModelRequest([TextInput("go")])],
        context=context,
        tools=tools,
        response_schema=response_schema,
        serializer=PydanticSerializer(),
    )


async def events_of(context: Context, *output: Mapping[str, object]) -> list[BaseEvent]:
    await ask_client(config(response(*output)).create(), context)
    return list(await context.stream.history.get_events())


def calls(events: list[BaseEvent]) -> list[BuiltinToolCallEvent]:
    return [e for e in events if isinstance(e, BuiltinToolCallEvent)]


def results(events: list[BaseEvent]) -> list[BuiltinToolResultEvent]:
    return [e for e in events if isinstance(e, BuiltinToolResultEvent)]


def completion(text: str = "ok", **extra: object) -> dict[str, object]:
    return {
        "id": "chatcmpl_1",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        **extra,
    }


def completion_chunk(delta: Mapping[str, object], finish_reason: str | None = None) -> dict[str, object]:
    return {
        "id": "chatcmpl_1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def completion_sse(chunks: Iterable[Mapping[str, object]]) -> httpx2.Response:
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})


def chat_config(api: MockAPI, *, streaming: bool = False) -> OpenAICompletionsConfig:
    return OpenAICompletionsConfig(
        model="test-model", api_key="test", max_retries=0, streaming=streaming, http_client=api.client()
    )
