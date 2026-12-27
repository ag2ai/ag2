# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import binascii
import json
import struct
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar, TypedDict

from aiohttp import web
from fast_depends.pydantic import PydanticSerializer
from multidict import CIMultiDictProxy
from typing_extensions import Unpack

from ag2 import Context
from ag2.config import BedrockConfig
from ag2.config.bedrock.config import BedrockConfigOverrides
from ag2.events import BaseEvent, ModelRequest, ModelResponse, TextInput
from ag2.response import ResponseProto
from ag2.testing import Gate
from ag2.tools.schemas import ToolSchema
from test.config._helpers import EventRecorder


def make_converse_response(
    content: Sequence[Mapping[str, object]] | None = None,
    stop_reason: str = "end_turn",
    usage: dict[str, int] | None = None,
) -> dict[str, object]:
    """Build a canned Converse API response."""
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": content if content is not None else [{"text": "ok"}],
            },
        },
        "stopReason": stop_reason,
        "usage": usage if usage is not None else {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
    }


class RequestBody(TypedDict):
    messages: list[dict[str, object]]


@dataclass(slots=True)
class BedrockRequest:
    path: str
    headers: CIMultiDictProxy[str]
    body: RequestBody

    @property
    def messages(self) -> list[dict[str, object]]:
        return self.body["messages"]


StreamFrame = tuple[str, dict[str, object]]


def text_stream(text: str) -> list[StreamFrame]:
    return [
        ("messageStart", {"role": "assistant"}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": text}}),
        ("contentBlockStop", {"contentBlockIndex": 0}),
        ("messageStop", {"stopReason": "end_turn"}),
    ]


class FakeBedrock:
    """Local Bedrock Runtime endpoint: records requests, answers with scripted payloads.

    ``stream_events`` are ``(event_type, payload)`` pairs, sent as AWS eventstream frames.
    ``status`` other than 200 answers every call with an error; ``gate`` holds replies until released.
    """

    def __init__(self) -> None:
        self.url = ""
        self.requests: list[BedrockRequest] = []
        self.response = make_converse_response()
        self.stream_events = text_stream("ok")
        self.follow_up_responses: list[dict[str, object]] = []
        self.final_text = "ok"
        self.status = 200
        self.gate: Gate | None = None

    def config(self, **overrides: Unpack[BedrockConfigOverrides]) -> BedrockConfig:
        return BedrockConfig(
            model="m1",
            region_name="us-east-1",
            aws_access_key_id="AKIDTEST",
            aws_secret_access_key="secret",
            endpoint_url=self.url,
        ).copy(**overrides)

    @property
    def body(self) -> RequestBody:
        [request] = self.requests
        return request.body

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_post("/model/{model}/converse", self._converse)
        app.router.add_post("/model/{model}/converse-stream", self._converse_stream)
        return app

    async def _record(self, request: web.Request) -> web.StreamResponse | None:
        self.requests.append(BedrockRequest(request.path, request.headers, await request.json()))
        if self.gate is not None:
            await self.gate.pause()
        if self.status != 200:
            return web.json_response({"message": "boom"}, status=self.status)
        return None

    async def _converse(self, request: web.Request) -> web.StreamResponse:
        if error := await self._record(request):
            return error
        if len(self.requests) == 1:
            return web.json_response(self.response)
        if self.follow_up_responses:
            return web.json_response(self.follow_up_responses.pop(0))
        return web.json_response(make_converse_response([{"text": self.final_text}]))

    async def _converse_stream(self, request: web.Request) -> web.StreamResponse:
        if error := await self._record(request):
            return error
        response = web.StreamResponse(headers={"content-type": "application/vnd.amazon.eventstream"})
        await response.prepare(request)
        frames = self.stream_events if len(self.requests) == 1 else text_stream(self.final_text)
        for event_type, payload in frames:
            await response.write(eventstream_frame(event_type, payload))
        await response.write_eof()
        return response


def eventstream_frame(event_type: str, payload: dict[str, object]) -> bytes:
    """One AWS eventstream message: prelude, headers, JSON payload, each CRC32-guarded."""
    headers = b"".join(
        _string_header(name, value)
        for name, value in (
            (":event-type", event_type),
            (":content-type", "application/json"),
            (":message-type", "event"),
        )
    )
    body = json.dumps(payload).encode()
    prelude = struct.pack("!II", 16 + len(headers) + len(body), len(headers))
    message = prelude + struct.pack("!I", binascii.crc32(prelude)) + headers + body
    return message + struct.pack("!I", binascii.crc32(message))


def _string_header(name: str, value: str) -> bytes:
    encoded_name, encoded_value = name.encode(), value.encode()
    # Header value type 7 is a string
    return (
        struct.pack("!B", len(encoded_name))
        + encoded_name
        + b"\x07"
        + struct.pack("!H", len(encoded_value))
        + encoded_value
    )


T = TypeVar("T")


async def ask(
    config: BedrockConfig,
    context: Context,
    *,
    tools: Iterable[ToolSchema] = (),
    response_schema: ResponseProto[T] | None = None,
) -> tuple[ModelResponse, list[BaseEvent]]:
    """One client call; returns the response and every event the client sent."""
    recorder = EventRecorder()
    with context.stream.sub_scope(recorder.capture):
        response = await config.create()(
            messages=[ModelRequest([TextInput("hello")])],
            context=context,
            tools=tools,
            response_schema=response_schema,
            serializer=PydanticSerializer(),
        )
    return response, recorder.events
