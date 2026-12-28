# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0
"""The remote transports against a real ACP agent, served on loopback.

Everywhere else the fake agent replaces the connection hook, which is what keeps
those tests fast and transport-agnostic — but it also means no test there opens a
socket. This file is the other half: an ordinary ``Agent.ask`` reaches an agent
over real HTTP and a real WebSocket, so what a request actually carries (the
configured headers, in particular) is asserted from the receiving end.
"""

import pytest

pytest.importorskip("websockets")
pytest.importorskip("h2")

import asyncio
import contextlib
import json
from collections.abc import AsyncGenerator, Callable
from functools import partial
from typing import Any, Never

import acp
import uvicorn
from acp import schema
from acp.core import AgentSideConnection
from acp.http.asgi import create_asgi_app

from ag2 import Agent, MemoryStream
from ag2.acp import ACPRemoteConfig
from ag2.acp.events import ACPModeChange
from ag2.events import Usage

REPLY = "hi from the wire"


class _EchoAgent:
    """A minimal ACP Agent: enough of one to carry a single turn."""

    def __init__(self, conn: AgentSideConnection) -> None:
        self.conn = conn

    def on_connect(self, conn: acp.Client) -> None:
        pass

    async def initialize(self, *args: object, **kwargs: object) -> schema.InitializeResponse:
        return schema.InitializeResponse(
            protocol_version=acp.PROTOCOL_VERSION,
            agent_info=schema.Implementation(name="echo", version="test"),
        )

    async def new_session(self, *args: object, **kwargs: object) -> schema.NewSessionResponse:
        return schema.NewSessionResponse(session_id="remote-session-1")

    async def prompt(self, session_id: str, *args: object, **kwargs: object) -> schema.PromptResponse:
        await self.conn.session_update(
            session_id=session_id,
            update=schema.AgentMessageChunk(content=schema.TextContentBlock(type="text", text=REPLY)),
        )
        await self.conn.session_update(
            session_id=session_id, update=schema.SessionUpdateTokenUsage(usage=schema.Usage(total_tokens=8))
        )
        return schema.PromptResponse(stop_reason="end_turn")

    async def _unsupported(self, *args: object, **kwargs: object) -> Never:
        raise AssertionError("Unexpected request outside the single echo turn")

    authenticate = auth_status = quota_status = logout = _unsupported
    list_providers = set_provider = disable_provider = _unsupported
    list_sessions = load_session = resume_session = fork_session = _unsupported
    delete_session = archive_session = unarchive_session = close_session = _unsupported
    session_status = session_options = set_session_title = set_session_mode = set_config_option = _unsupported
    cancel = notify_mcp = ext_method = ext_notification = _unsupported


class _EarlyResponse:
    """Keep the prompt POST open until the client sees idle work after the SSE response."""

    def __init__(self) -> None:
        self.received = asyncio.Event()

    async def on_mode(self, event: ACPModeChange) -> None:
        self.received.set()

    async def send(self, method: str, send: Callable, message: dict[str, Any]) -> None:
        if method == "POST":
            await asyncio.wait_for(self.received.wait(), timeout=5)
        await send(message)
        if method == "GET" and b'"stopReason"' in message.get("body", b""):
            for update in (
                {"sessionUpdate": "token_usage", "usage": {"totalTokens": 100}},
                {"sessionUpdate": "current_mode_update", "currentModeId": "idle"},
            ):
                params = {"sessionId": "remote-session-1", "update": update}
                frame = json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": params})
                await send({**message, "body": f"data: {frame}\n\n".encode()})


@contextlib.asynccontextmanager
async def _served_agent(early: _EarlyResponse | None = None) -> AsyncGenerator[tuple[int, list[dict[str, str]]]]:
    """Serve ``_EchoAgent`` on a loopback port, recording every request's headers.

    The ASGI app handles both the HTTP and the WebSocket transport, so one server
    answers whichever URL scheme a test points at it.
    """
    requests: list[dict[str, str]] = []
    app = create_asgi_app(_EchoAgent)

    async def recording(scope: dict[str, Any], receive: Callable, send: Callable) -> None:
        if scope["type"] in ("http", "websocket"):
            requests.append({k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]})
            if early and "acp-session-id" in requests[-1]:
                send = partial(early.send, scope["method"], send)
        await app(scope, receive, send)

    config = uvicorn.Config(recording, host="127.0.0.1", port=0, log_level="warning")
    # Bound here rather than inside `serve()` so the port is known up front.
    # `bind_socket()` only binds; listening now lets the kernel queue a client that
    # connects before the `serve()` task first runs, instead of refusing it.
    sock = config.bind_socket()
    sock.listen()
    server = uvicorn.Server(config)
    serving = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        yield sock.getsockname()[1], requests
    finally:
        server.should_exit = True
        await serving
        sock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["http", "ws"], ids=["http", "websocket"])
async def test_a_turn_crosses_a_real_connection(scheme: str) -> None:
    async with _served_agent() as (port, _):
        cfg = ACPRemoteConfig(url=f"{scheme}://127.0.0.1:{port}/acp", expose_tools=False)
        try:
            reply = await Agent("acp", config=cfg).ask("hello")
        finally:
            await cfg.aclose()

    assert reply.body == REPLY
    assert reply.response.usage == Usage(total_tokens=8)


@pytest.mark.asyncio
async def test_http_prompt_ends_at_sse_response_even_before_post_acknowledgement() -> None:
    early = _EarlyResponse()
    stream = MemoryStream()
    stream.where(ACPModeChange).subscribe(early.on_mode)
    async with (
        _served_agent(early) as (port, _),
        ACPRemoteConfig(url=f"http://127.0.0.1:{port}/acp", expose_tools=False) as cfg,
    ):
        reply = await Agent("acp", config=cfg).ask("hello", stream=stream)

    assert early.received.is_set()
    assert reply.response.usage == Usage(total_tokens=8)


@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["http", "ws"], ids=["http", "websocket"])
async def test_configured_headers_are_sent_with_every_request(scheme: str) -> None:
    """This is how a bearer-token gateway is reached, so no request may skip them."""
    async with _served_agent() as (port, requests):
        cfg = ACPRemoteConfig(
            url=f"{scheme}://127.0.0.1:{port}/acp",
            headers={"Authorization": "Bearer t0ken", "X-Tenant": "acme"},
            expose_tools=False,
        )
        try:
            await Agent("acp", config=cfg).ask("hello")
        finally:
            await cfg.aclose()

    assert requests, "the agent was never reached, so nothing was carried"
    assert all(r.get("authorization") == "Bearer t0ken" for r in requests)
    assert all(r.get("x-tenant") == "acme" for r in requests)


@pytest.mark.asyncio
async def test_no_headers_configured_sends_no_authorization() -> None:
    async with _served_agent() as (port, requests):
        cfg = ACPRemoteConfig(url=f"http://127.0.0.1:{port}/acp", expose_tools=False)
        try:
            await Agent("acp", config=cfg).ask("hello")
        finally:
            await cfg.aclose()

    assert requests
    assert not any("authorization" in r for r in requests)
