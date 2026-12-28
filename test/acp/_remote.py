# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Transport fixtures for scripted ACP agents. Requires the optional HTTP extra."""

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any, cast

import acp
import httpx2
import uvicorn
from acp import schema
from acp.core import AgentSideConnection
from acp.http.asgi import create_asgi_app

from ag2.acp import ACPRemoteConfig
from ag2.acp.events import ACPModeChange
from ag2.acp.testing import FAKE_SESSION_ID, ACPTurn, FakeACPConnection


def _scripted_agent(turns: tuple[ACPTurn, ...], conn: AgentSideConnection) -> acp.Agent:
    # The SDK routes only implemented methods. The script needs no stubs for
    # unsupported requests such as authentication or session management.
    return cast(acp.Agent, FakeACPConnection(conn, iter(turns)))


def _frame(update: schema.SessionUpdateTokenUsage | schema.CurrentModeUpdate) -> bytes:
    params = schema.SessionNotification(session_id=FAKE_SESSION_ID, update=update)
    frame = json.dumps({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": params.model_dump(by_alias=True, exclude_none=True),
    })
    return f"data: {frame}\n\n".encode()


@dataclass
class _Stream(httpx2.AsyncByteStream):
    stream: httpx2.AsyncByteStream
    wrap: Callable[[httpx2.AsyncByteStream], AsyncIterator[bytes]]

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self.wrap(self.stream)

    async def aclose(self) -> None:
        await self.stream.aclose()


class IdleBeforePost(httpx2.AsyncHTTPTransport):
    """Keep the real loopback transport but interleave idle SSE with the second POST."""

    def __init__(self, idle: schema.Usage, stage: str) -> None:
        super().__init__()
        self.idle = idle
        self.stage = stage
        self.sending = asyncio.Event()
        self.received = asyncio.Event()
        self.handled = asyncio.Event()
        self.prompts = 0

    async def on_mode(self, event: ACPModeChange) -> None:
        self.handled.set()

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST" and json.loads(request.content).get("method") == "session/prompt":
            self.prompts += 1
            if self.prompts == 2:
                assert isinstance(request.stream, httpx2.AsyncByteStream)
                request.stream = _Stream(request.stream, self._body)
        response = await super().handle_async_request(request)
        if request.method == "GET" and "acp-session-id" in request.headers:
            assert isinstance(response.stream, httpx2.AsyncByteStream)
            response.stream = _Stream(response.stream, self._sse)
        return response

    async def _body(self, stream: httpx2.AsyncByteStream) -> AsyncIterator[bytes]:
        self.sending.set()
        await self.received.wait()
        if self.stage == "handled":
            await self.handled.wait()
        async for chunk in stream:
            yield chunk

    async def _sse(self, stream: httpx2.AsyncByteStream) -> AsyncIterator[bytes]:
        async for chunk in stream:
            yield chunk
            if b'"stopReason"' in chunk and not self.received.is_set():
                await self.sending.wait()
                # Wake the sender before or after the SDK puts this frame in its inbox.
                if self.stage == "inbox":
                    self.received.set()
                yield _frame(schema.SessionUpdateTokenUsage(usage=self.idle))
                self.received.set()
                yield _frame(schema.CurrentModeUpdate(current_mode_id="idle"))


@dataclass(slots=True, kw_only=True)
class QueuedPostConfig(ACPRemoteConfig):
    http: httpx2.AsyncBaseTransport

    def _http_transport(self) -> httpx2.AsyncBaseTransport:
        return self.http


class EarlyResponse:
    """Keep the prompt POST open until the client sees idle work after the SSE response."""

    def __init__(self, idle: schema.Usage) -> None:
        self.idle = idle
        self.received = asyncio.Event()

    async def on_mode(self, event: ACPModeChange) -> None:
        self.received.set()

    async def send(self, method: str, send: Callable, message: dict[str, Any]) -> None:
        if method == "POST":
            await asyncio.wait_for(self.received.wait(), timeout=5)
        await send(message)
        if method == "GET" and b'"stopReason"' in message.get("body", b""):
            for update in (
                schema.SessionUpdateTokenUsage(usage=self.idle),
                schema.CurrentModeUpdate(current_mode_id="idle"),
            ):
                await send({**message, "body": _frame(update)})


class _RecordingApp:
    def __init__(self, turns: tuple[ACPTurn, ...], early: EarlyResponse | None) -> None:
        self.app = create_asgi_app(partial(_scripted_agent, turns))
        self.early = early
        self.requests: list[dict[str, str]] = []

    async def __call__(self, scope: dict[str, Any], receive: Callable, send: Callable) -> None:
        if scope["type"] in ("http", "websocket"):
            headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
            self.requests.append(headers)
            if self.early and "acp-session-id" in headers:
                send = partial(self.early.send, scope["method"], send)
        await self.app(scope, receive, send)


@asynccontextmanager
async def served_agent(
    *turns: ACPTurn, early: EarlyResponse | None = None
) -> AsyncGenerator[tuple[int, list[dict[str, str]]]]:
    """Serve the same scripted turns over HTTP or WebSocket, recording request headers."""
    app = _RecordingApp(turns, early)
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    # Listen before starting the server so the first connection can queue immediately.
    sock = config.bind_socket()
    sock.listen()
    server = uvicorn.Server(config)
    serving = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        yield sock.getsockname()[1], app.requests
    finally:
        server.should_exit = True
        await serving
        sock.close()
