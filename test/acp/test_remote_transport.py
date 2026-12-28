# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Remote ACP turns over loopback HTTP/WebSocket and controlled POST timing."""

import pytest

pytest.importorskip("websockets")
pytest.importorskip("h2")

from acp import schema

from ag2 import Agent, MemoryStream
from ag2.acp import ACPRemoteConfig
from ag2.acp.events import ACPModeChange
from ag2.acp.testing import ACPTurn
from ag2.events import Usage
from test.acp._remote import EarlyResponse, IdleBeforePost, QueuedPostConfig, served_agent

REPLY = "hi from the wire"


@pytest.fixture
def turn() -> ACPTurn:
    return ACPTurn(
        updates=[schema.AgentMessageChunk(content=schema.TextContentBlock(type="text", text=REPLY))],
        usage=schema.Usage(total_tokens=8),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["http", "ws"], ids=["http", "websocket"])
async def test_a_turn_crosses_a_real_connection(scheme: str, turn: ACPTurn) -> None:
    async with (
        served_agent(turn) as (port, _),
        ACPRemoteConfig(url=f"{scheme}://127.0.0.1:{port}/acp", expose_tools=False) as cfg,
    ):
        reply = await Agent("acp", config=cfg).ask("hello")

    assert reply.body == REPLY
    assert reply.response.usage == Usage(total_tokens=8)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["inbox", "dispatched", "handled"])
async def test_http_prompt_excludes_idle_usage_queued_before_post_start(turn: ACPTurn, stage: str) -> None:
    http = IdleBeforePost(idle=schema.Usage(total_tokens=100), stage=stage)
    stream = MemoryStream()
    stream.where(ACPModeChange).subscribe(http.on_mode)
    async with (
        served_agent(turn, turn) as (port, _),
        QueuedPostConfig(url=f"http://127.0.0.1:{port}/acp", http=http, expose_tools=False, turn_timeout=5) as cfg,
    ):
        first = await Agent("acp", config=cfg).ask("one", stream=stream)
        second = await first.ask("two")

    assert http.handled.is_set()
    assert first.body == second.body == REPLY
    assert first.response.usage == second.response.usage == Usage(total_tokens=8)
    assert (await second.usage()).total == Usage(total_tokens=16)


@pytest.mark.asyncio
async def test_http_prompt_ends_at_sse_response_even_before_post_acknowledgement(turn: ACPTurn) -> None:
    early = EarlyResponse(idle=schema.Usage(total_tokens=100))
    stream = MemoryStream()
    stream.where(ACPModeChange).subscribe(early.on_mode)
    async with (
        served_agent(turn, early=early) as (port, _),
        ACPRemoteConfig(url=f"http://127.0.0.1:{port}/acp", expose_tools=False) as cfg,
    ):
        reply = await Agent("acp", config=cfg).ask("hello", stream=stream)

    assert early.received.is_set()
    assert reply.response.usage == Usage(total_tokens=8)


@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["http", "ws"], ids=["http", "websocket"])
async def test_configured_headers_are_sent_with_every_request(scheme: str, turn: ACPTurn) -> None:
    """This is how a bearer-token gateway is reached, so no request may skip them."""
    async with (
        served_agent(turn) as (port, requests),
        ACPRemoteConfig(
            url=f"{scheme}://127.0.0.1:{port}/acp",
            headers={"Authorization": "Bearer t0ken", "X-Tenant": "acme"},
            expose_tools=False,
        ) as cfg,
    ):
        await Agent("acp", config=cfg).ask("hello")

    assert requests, "the agent was never reached, so nothing was carried"
    assert all(r.get("authorization") == "Bearer t0ken" and r.get("x-tenant") == "acme" for r in requests)


@pytest.mark.asyncio
async def test_no_headers_configured_sends_no_authorization(turn: ACPTurn) -> None:
    async with (
        served_agent(turn) as (port, requests),
        ACPRemoteConfig(url=f"http://127.0.0.1:{port}/acp", expose_tools=False) as cfg,
    ):
        await Agent("acp", config=cfg).ask("hello")

    assert requests
    assert not any("authorization" in r for r in requests)
