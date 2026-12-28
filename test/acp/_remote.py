# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Transport fixtures for scripted ACP agents. Requires the optional HTTP extra."""

import asyncio
import json
from asyncio.subprocess import Process
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import Any, cast

import acp
import httpx2
import uvicorn
from acp import schema
from acp._transport import Transport, memory_transport_pair
from acp.core import AgentSideConnection, ClientSideConnection
from acp.http.asgi import create_asgi_app

from ag2.acp import ACPRemoteConfig
from ag2.acp.bridge import ACPBridge, connect_client
from ag2.acp.events import ACPModeChange
from ag2.acp.remote import _observe_post
from ag2.acp.testing import FAKE_SESSION_ID, ACPTurn, FakeACPConnection


def _scripted_agent(turns: tuple[ACPTurn, ...], conn: AgentSideConnection) -> acp.Agent:
    # The SDK routes only implemented methods. The script needs no stubs for
    # unsupported requests such as authentication or session management.
    return cast(acp.Agent, FakeACPConnection(conn, iter(turns)))


@dataclass
class _DelayedPost:
    """Simulate a POST whose body starts between receipt and dispatch of idle usage."""

    stream: Transport
    agent: AgentSideConnection
    client: ACPBridge
    idle: schema.Usage
    received: asyncio.Event = field(default_factory=asyncio.Event)

    async def receive(self) -> dict[str, Any] | None:
        message = await self.stream.receive()
        if message and message.get("method") == "session/update":
            self.received.set()
        return message

    async def send(self, message: dict[str, Any]) -> None:
        if message.get("method") == "session/prompt":
            request = httpx2.Request("POST", "https://example.com/acp", json=message)
            await _observe_post(self.client.state, request)
            self.received.clear()
            await self.agent.session_update(FAKE_SESSION_ID, schema.SessionUpdateTokenUsage(usage=self.idle))
            # Wait directly: receive() must wake this sender before the SDK
            # schedules the notification handler, with no intermediate task.
            await self.received.wait()
            await request.extensions["trace"]("http11.send_request_body.started", {})
        await self.stream.send(message)

    async def close(self) -> None:
        await self.stream.close()


@dataclass(slots=True, kw_only=True)
class QueuedPostConfig(ACPRemoteConfig):
    """Run the real SDK dispatch loop with a deterministic POST start."""

    url: str = "https://example.com/acp"
    expose_tools: bool = False
    turn_timeout: float | None = 5
    turn: ACPTurn
    idle: schema.Usage

    @asynccontextmanager
    async def _connect_transport(
        self, client: acp.Client
    ) -> AsyncGenerator[tuple[ClientSideConnection, Process | None]]:
        assert isinstance(client, ACPBridge)
        local, peer = memory_transport_pair()
        async with (
            AgentSideConnection(partial(_scripted_agent, (self.turn,)), peer) as agent,
            connect_client(client, _DelayedPost(local, agent, client, self.idle)) as conn,
        ):
            yield conn, None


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
                params = schema.SessionNotification(session_id=FAKE_SESSION_ID, update=update)
                frame = json.dumps({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": params.model_dump(by_alias=True, exclude_none=True),
                })
                await send({**message, "body": f"data: {frame}\n\n".encode()})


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
