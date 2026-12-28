# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Remote ACP turns over loopback HTTP and WebSocket connections."""

import asyncio

import pytest

pytest.importorskip("websockets")
pytest.importorskip("h2")

from acp import schema
from acp.core import AgentSideConnection

from ag2 import Agent, MemoryStream
from ag2.acp import ACPRemoteConfig
from ag2.acp.events import ACPModeChange
from ag2.acp.testing import FAKE_SESSION_ID, ACPTurn
from ag2.events import ModelMessageChunk, Usage
from ag2.testing import Gate
from test.acp._remote import served_agent

REPLY = "hi from the wire"


@pytest.fixture
def turn() -> ACPTurn:
    return ACPTurn(
        updates=[schema.AgentMessageChunk(content=schema.TextContentBlock(type="text", text=REPLY))],
        usage=schema.Usage(total_tokens=8),
    )


async def _flush_updates(stream: MemoryStream, connection: AgentSideConnection) -> None:
    # A mode change is observable on the client and travels on the same stream.
    async with stream.get(ACPModeChange) as received:
        await connection.session_update(FAKE_SESSION_ID, schema.CurrentModeUpdate(current_mode_id="idle"))
        await asyncio.wait_for(received, timeout=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["http", "ws"], ids=["http", "websocket"])
async def test_usage_between_prompts_is_not_charged_to_either_turn(scheme: str, turn: ACPTurn) -> None:
    stream = MemoryStream()
    async with (
        served_agent(turn, turn) as (port, server),
        ACPRemoteConfig(url=f"{scheme}://127.0.0.1:{port}/acp", expose_tools=False) as cfg,
    ):
        first = await Agent("acp", config=cfg).ask("one", stream=stream)
        assert server.connection is not None
        await server.connection.session_update(
            FAKE_SESSION_ID, schema.SessionUpdateTokenUsage(usage=schema.Usage(total_tokens=100))
        )
        await _flush_updates(stream, server.connection)
        second = await first.ask("two")

    assert first.body == second.body == REPLY
    assert first.response.usage == second.response.usage == Usage(total_tokens=8)
    assert (await second.usage()).total == Usage(total_tokens=16)


@pytest.mark.asyncio
async def test_usage_stops_at_sse_response_before_post_acknowledgement(turn: ACPTurn) -> None:
    stream = MemoryStream()
    async with (
        served_agent(turn) as (port, server),
        ACPRemoteConfig(url=f"http://127.0.0.1:{port}/acp", expose_tools=False) as cfg,
        stream.get(ModelMessageChunk) as chunk,
    ):
        server.post_ack = Gate()
        async with asyncio.TaskGroup() as tasks:
            reply = tasks.create_task(Agent("acp", config=cfg).ask("hello", stream=stream))
            try:
                await server.post_ack.wait_until_running()
                await asyncio.wait_for(chunk, timeout=5)
                assert server.connection is not None
                await _flush_updates(stream, server.connection)
                await server.connection.session_update(
                    FAKE_SESSION_ID, schema.SessionUpdateTokenUsage(usage=schema.Usage(total_tokens=200))
                )
                await _flush_updates(stream, server.connection)
            finally:
                server.post_ack.release()

    assert reply.result().response.usage == Usage(total_tokens=8)


@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["http", "ws"], ids=["http", "websocket"])
async def test_configured_headers_are_sent_with_every_request(scheme: str, turn: ACPTurn) -> None:
    """This is how a bearer-token gateway is reached, so no request may skip them."""
    async with (
        served_agent(turn) as (port, server),
        ACPRemoteConfig(
            url=f"{scheme}://127.0.0.1:{port}/acp",
            headers={"Authorization": "Bearer t0ken", "X-Tenant": "acme"},
            expose_tools=False,
        ) as cfg,
    ):
        await Agent("acp", config=cfg).ask("hello")

    assert server.requests
    assert all(r.get("authorization") == "Bearer t0ken" and r.get("x-tenant") == "acme" for r in server.requests)


@pytest.mark.asyncio
async def test_no_headers_configured_sends_no_authorization(turn: ACPTurn) -> None:
    async with (
        served_agent(turn) as (port, server),
        ACPRemoteConfig(url=f"http://127.0.0.1:{port}/acp", expose_tools=False) as cfg,
    ):
        await Agent("acp", config=cfg).ask("hello")

    assert server.requests
    assert all("authorization" not in r for r in server.requests)
