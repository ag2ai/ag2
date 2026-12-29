# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Loopback ACP server for HTTP and WebSocket tests."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from functools import partial
from typing import cast

import acp
import uvicorn
from acp.core import AgentSideConnection
from acp.http.asgi import create_asgi_app
from acp.http.protocol import SESSION_ID_HEADER
from starlette.datastructures import Headers
from starlette.types import Message, Receive, Scope, Send

from ag2.acp.testing import ACPTurn, FakeACPConnection
from ag2.testing import Gate


async def _after_ack(gate: Gate, send: Send, message: Message) -> None:
    await gate.pause()
    await send(message)


class ScriptedServer:
    """Run scripted turns and expose the SDK connection for updates between turns."""

    def __init__(self, turns: tuple[ACPTurn, ...]) -> None:
        self.turns = turns
        self.connection: AgentSideConnection | None = None
        self.requests: list[Headers] = []
        self.post_ack: Gate | None = None
        self.app = create_asgi_app(self._agent)

    def _agent(self, conn: AgentSideConnection) -> acp.Agent:
        self.connection = conn
        # The SDK routes only implemented methods. The script needs no stubs for
        # unsupported requests such as authentication or session management.
        return cast(acp.Agent, FakeACPConnection(conn, iter(self.turns)))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket"):
            headers = Headers(scope=scope)
            self.requests.append(headers)
            # Delay only the session POST acknowledgement, not its delivery to
            # the SDK or the independent stream carrying the prompt response.
            if self.post_ack is not None and scope.get("method") == "POST" and SESSION_ID_HEADER in headers:
                send = partial(_after_ack, self.post_ack, send)
        await self.app(scope, receive, send)


@asynccontextmanager
async def served_agent(*turns: ACPTurn) -> AsyncGenerator[tuple[int, ScriptedServer]]:
    """Serve the same scripted turns over HTTP or WebSocket, recording request headers."""
    app = ScriptedServer(turns)
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    # Listen before starting the server so the first connection can queue immediately.
    sock = config.bind_socket()
    sock.listen()
    server = uvicorn.Server(config)
    serving = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        yield sock.getsockname()[1], app
    finally:
        server.should_exit = True
        await serving
        sock.close()
