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

Use the scripted agent behind ``duplex_acp_config``: unlike ``fake_acp_config``,
this passes every notification through the SDK's real dispatch queue.
"""

import asyncio
from functools import partial
from typing import Any

import acp
import pytest
from acp import schema
from acp.connection import StreamDirection, StreamEvent

from ag2 import Agent
from ag2.acp import ACPConfig
from ag2.acp.bridge import make_bridge
from ag2.acp.testing import FAKE_SESSION_ID, ACPTurn, FakeACPConnection, duplex_acp_config
from ag2.events import ModelMessageChunk, Usage

# Enough that unserialized handlers cannot plausibly stay in order by luck, and
# small enough to stay fast.
CHUNKS = 200

# Each chunk is one digit of its own index, so the assembled text pins order as
# well as completeness: a short read is a truncated tail, a scrambled one is not.
EXPECTED = "".join(str(i % 10) for i in range(CHUNKS))


def _chunk(text: str) -> schema.AgentMessageChunk:
    return schema.AgentMessageChunk(content=schema.TextContentBlock(type="text", text=text))


async def _other_session_usage(conn: acp.Client) -> None:
    await conn.session_update(
        session_id="other", update=schema.SessionUpdateTokenUsage(usage=schema.Usage(total_tokens=1000))
    )


def _chunking_agent(
    conn: acp.Client, *, calls: list[schema.ClientCapabilities | None] | None = None
) -> FakeACPConnection:
    # No pause between the last chunk, the usage notification and the response.
    turn = ACPTurn(
        updates=[_chunk(digit) for digit in EXPECTED],
        usage=schema.Usage(total_tokens=42),
        on_prompt=partial(_other_session_usage, conn),
    )
    return FakeACPConnection(conn, iter([turn]), initialize_calls=calls)


class LegacyResponse(schema.PromptResponse):
    # Put usage on the wire even though SDK 1.2 no longer declares this field.
    usage: schema.Usage


class LegacyAgent(FakeACPConnection):
    async def prompt(self, **kwargs: Any) -> schema.PromptResponse:
        response = await super().prompt(**kwargs)
        return LegacyResponse(
            stop_reason=response.stop_reason, usage=schema.Usage(input_tokens=8, output_tokens=2, total_tokens=10)
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("update_total", [None, 0, 7])
async def test_only_token_usage_updates_count(update_total: int | None, caplog: pytest.LogCaptureFixture) -> None:
    usage = schema.Usage(total_tokens=update_total) if update_total is not None else None
    turn = ACPTurn(updates=[_chunk("done")], usage=usage)
    async with duplex_acp_config(partial(LegacyAgent, turns=iter([turn]))) as cfg:
        reply = await Agent("acp", config=cfg).ask("hello")

    assert reply.response.usage == Usage(total_tokens=update_total)
    assert not any("usage" in message.lower() for message in caplog.messages)


@pytest.mark.asyncio
async def test_usage_stops_at_response_even_when_the_sdk_reports_the_request_later() -> None:
    # HTTP can deliver the SSE response before the POST acknowledgement.
    bridge = make_bridge(ACPConfig())
    bridge.state.start_usage(FAKE_SESSION_ID)
    await bridge.session_update(FAKE_SESSION_ID, schema.SessionUpdateTokenUsage(usage=schema.Usage(total_tokens=8)))
    response = StreamEvent(StreamDirection.INCOMING, {"id": 1, "result": {"stopReason": "end_turn"}})
    snapshot = bridge.state.observe_prompt(response)
    assert snapshot is not None
    await snapshot

    await bridge.session_update(FAKE_SESSION_ID, schema.SessionUpdateTokenUsage(usage=schema.Usage(total_tokens=100)))
    bridge.state.observe_prompt(StreamEvent(StreamDirection.OUTGOING, {"id": 1, "method": "session/prompt"}))

    assert bridge.state.turn_usage == Usage(total_tokens=8)


async def _hang_after_partial_reply(conn: acp.Client) -> None:
    await conn.session_update(
        session_id=FAKE_SESSION_ID, update=schema.SessionUpdateTokenUsage(usage=schema.Usage(total_tokens=8))
    )
    await conn.session_update(session_id=FAKE_SESSION_ID, update=_chunk("partial"))
    # ACPTurn(hang=True) honours cancellation. This agent ignores it.
    await asyncio.Event().wait()


def _unresponsive_agent(conn: acp.Client) -> FakeACPConnection:
    turn = ACPTurn(on_prompt=partial(_hang_after_partial_reply, conn))
    return FakeACPConnection(conn, iter([turn]))


@pytest.mark.asyncio
async def test_hard_stop_without_prompt_response_does_not_charge_partial_usage() -> None:
    async with duplex_acp_config(_unresponsive_agent, turn_timeout=0.3, cancel_timeout=0.1) as cfg:
        reply = await Agent("acp", config=cfg).ask("hello")

    assert reply.body == "partial"
    assert reply.response.finish_reason == "timeout"
    assert reply.response.usage == Usage()
    assert (await reply.usage()).records == ()


@pytest.mark.asyncio
async def test_every_streamed_chunk_reaches_the_reply_in_order() -> None:
    """Unguarded, this loses the tail (no settle) or scrambles it (no ordering)."""
    calls: list[schema.ClientCapabilities | None] = []
    async with duplex_acp_config(partial(_chunking_agent, calls=calls)) as cfg:
        reply = await Agent("acp", config=cfg).ask("stream")

    [caps] = calls
    assert caps is not None and caps.session is not None and caps.session.token_usage is not None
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
    async with duplex_acp_config(_chunking_agent) as cfg, Agent("acp", config=cfg).run("stream") as run:
        run.stream.subscribe(lambda e: chunks.append(e.content) if isinstance(e, ModelMessageChunk) else None)
        reply = await run.result()

    assert len(chunks) == CHUNKS
    assert "".join(chunks) == reply.body == EXPECTED
