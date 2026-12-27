# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0
"""A turn reads out every update that preceded its response, in the order sent.

Two guarantees, from two places. Completeness is the SDK's: ``session/prompt``
does not return until the session's in-flight ``session/update`` handlers have
returned, so a turn read after the response is not short of its tail. Order is
AG2's: the SDK spawns a task per notification, so handlers that await — and this
one does, it sends to the run's stream — would otherwise interleave and scramble
the chunks (see :mod:`ag2.acp.dispatch`).

This needs a real ACP connection: ``fake_acp_config`` calls the client's
``session_update`` directly, so it never spawns the tasks that cause this.
``duplex_acp_config`` gives the genuine connection without a subprocess.
"""

from typing import Any

import acp
import pytest
from acp import schema

from ag2 import Agent, Context
from ag2.acp.events import ACPModeChange
from ag2.acp.testing import duplex_acp_config
from ag2.events import ModelMessage, ModelMessageChunk, Usage

# Enough that unserialized handlers cannot plausibly stay in order by luck, and
# small enough to stay fast.
CHUNKS = 200

# Each chunk is one digit of its own index, so the assembled text pins order as
# well as completeness: a short read is a truncated tail, a scrambled one is not.
EXPECTED = "".join(str(i % 10) for i in range(CHUNKS))


class ChunkingAgent:
    """An ACP agent that streams ``CHUNKS`` message chunks, then ends the turn.

    The shape is the point: every ``session/update`` is written, then
    ``session/prompt`` returns, with nothing in between that would let the client
    catch up. That is what a real CLI agent does on a fast turn.
    """

    def __init__(self) -> None:
        self.report_usage = False

    def on_connect(self, conn: acp.Client) -> None:
        self.conn = conn

    async def initialize(self, **kwargs: Any) -> schema.InitializeResponse:
        caps = kwargs.get("client_capabilities")
        self.report_usage = caps is not None and caps.session is not None and caps.session.token_usage is not None
        return schema.InitializeResponse(
            protocol_version=acp.PROTOCOL_VERSION,
            agent_info=schema.Implementation(name="chunker", version="test"),
        )

    async def new_session(self, **kwargs: Any) -> schema.NewSessionResponse:
        return schema.NewSessionResponse(session_id="chunk-session-1")

    async def prompt(self, *, session_id: str, **kwargs: Any) -> schema.PromptResponse:
        for i in range(CHUNKS):
            await self.conn.session_update(
                session_id=session_id,
                update=schema.AgentMessageChunk(content=schema.TextContentBlock(type="text", text=str(i % 10))),
            )
        if self.report_usage:
            await self.conn.session_update(
                session_id=session_id, update=schema.SessionUpdateTokenUsage(usage=schema.Usage(total_tokens=42))
            )
        return schema.PromptResponse(stop_reason="end_turn")


class BackgroundUsageAgent(ChunkingAgent):
    idle_work_received = False

    async def prompt(self, *, session_id: str, **kwargs: Any) -> schema.PromptResponse:
        self.session_id = session_id
        await self.conn.session_update(
            session_id="other", update=schema.SessionUpdateTokenUsage(usage=schema.Usage(total_tokens=1000))
        )
        return await super().prompt(session_id=session_id, **kwargs)

    async def report_idle_work(self, event: ModelMessage, context: Context) -> None:
        # The prompt has returned, but ask() is still publishing the final message.
        # Wait for the next notification as a barrier, not a timing-dependent sleep.
        async with context.stream.get(ACPModeChange) as received:
            await self.conn.session_update(
                session_id=self.session_id, update=schema.SessionUpdateTokenUsage(usage=schema.Usage(total_tokens=100))
            )
            await self.conn.session_update(
                session_id=self.session_id, update=schema.CurrentModeUpdate(current_mode_id="idle")
            )
            await received
            self.idle_work_received = True


@pytest.mark.asyncio
async def test_usage_excludes_other_sessions_and_work_after_prompt() -> None:
    agent = BackgroundUsageAgent()
    cfg = duplex_acp_config(agent)
    try:
        async with Agent("acp", config=cfg).run("one") as run:
            run.stream.where(ModelMessage).subscribe(agent.report_idle_work)
            first = await run.result()
        assert agent.idle_work_received
        second = await first.ask("two")
    finally:
        await cfg.aclose()

    assert first.response.usage == second.response.usage == Usage(total_tokens=42)
    assert (await second.usage()).total == Usage(total_tokens=84)


@pytest.mark.asyncio
async def test_every_streamed_chunk_reaches_the_reply_in_order() -> None:
    """Unguarded, this loses the tail (no settle) or scrambles it (no ordering)."""
    cfg = duplex_acp_config(ChunkingAgent())

    try:
        reply = await Agent("acp", config=cfg).ask("stream")
    finally:
        await cfg.aclose()

    # Compared whole rather than by length: a truncated tail and a reordered
    # middle both fail, and the digits say which one happened.
    assert reply.body == EXPECTED
    assert reply.response.usage == Usage(total_tokens=42)


@pytest.mark.asyncio
async def test_the_stream_and_the_reply_carry_the_same_chunks() -> None:
    """Nothing is dropped or reordered between the stream and the assembled body.

    Order is asserted on the stream too, not just on the body: updates are handled
    one at a time in the order they were read off the wire, so a subscriber sees
    the agent's chunks in the order the agent sent them. Drop that serialization
    and this is the test that fails — the stream shows the interleaving directly.
    """
    chunks: list[str] = []
    cfg = duplex_acp_config(ChunkingAgent())

    try:
        async with Agent("acp", config=cfg).run("stream") as run:
            run.stream.subscribe(lambda e: chunks.append(e.content) if isinstance(e, ModelMessageChunk) else None)
            reply = await run.result()
    finally:
        await cfg.aclose()

    assert len(chunks) == CHUNKS
    assert "".join(chunks) == reply.body == EXPECTED
