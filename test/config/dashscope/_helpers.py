# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import dashscope
from aiohttp import web
from aiohttp.test_utils import TestServer
from dashscope.legacy_1x.api_entities.aio_session import close_shared_aio_session
from fast_depends.pydantic import PydanticSerializer

from ag2 import Context
from ag2.config import DashScopeConfig
from ag2.events import ModelRequest, ModelResponse
from ag2.tools.schemas import ToolSchema


def payload(
    content: str | list[dict[str, str]],
    *,
    finish_reason: str | None = "stop",
    usage: dict[str, int] | None = None,
    **message_fields: object,
) -> dict[str, object]:
    message = {"role": "assistant", "content": content, **message_fields}
    choice = {"message": message, "finish_reason": finish_reason}
    return {"request_id": "offline", "output": {"choices": [choice]}, "usage": usage}


@dataclass
class DashScopeServer:
    replies: tuple[dict[str, object], ...]
    streaming: bool
    status: int
    requests: list[dict[str, object]] = field(default_factory=list)
    base_url: str = ""

    def config(self, model: str = "qwen-vl-max") -> DashScopeConfig:
        return DashScopeConfig(model=model, api_key="offline", base_url=self.base_url, streaming=self.streaming)

    async def handle(self, request: web.Request) -> web.Response:
        assert request.headers["Authorization"] == "Bearer offline"
        assert request.headers.get("X-DashScope-SSE") == ("enable" if self.streaming else None)
        self.requests.append(await request.json())
        if self.streaming and self.status == 200:
            body = "".join(
                f"id:{i}\nevent:result\ndata: {json.dumps(chunk)}\n\n" for i, chunk in enumerate(self.replies, start=1)
            )
            return web.Response(text=body, content_type="text/event-stream")
        return web.json_response(self.replies[len(self.requests) - 1], status=self.status)


@asynccontextmanager
async def serve(
    *replies: dict[str, object], streaming: bool = False, status: int = 200
) -> AsyncGenerator[DashScopeServer]:
    """Serve successive JSON replies or the chunks of one SSE response through the real SDK."""
    endpoint = DashScopeServer(replies, streaming, status)
    app = web.Application()
    app.router.add_post("/api/v1/services/aigc/multimodal-generation/generation", endpoint.handle)
    original_base_url = dashscope.base_http_api_url
    async with TestServer(app) as server:
        endpoint.base_url = str(server.make_url("/api/v1"))
        try:
            yield endpoint
        finally:
            dashscope.base_http_api_url = original_base_url
            await close_shared_aio_session()


async def ask(
    config: DashScopeConfig, context: Context, prompt: str = "Describe", *, tools: Iterable[ToolSchema] = ()
) -> ModelResponse:
    return await config.create()(
        [ModelRequest.ensure_request([prompt])],
        context,
        tools=tools,
        response_schema=None,
        serializer=PydanticSerializer(),
    )
