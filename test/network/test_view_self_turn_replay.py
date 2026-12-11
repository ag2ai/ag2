# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Regression tests ensuring network agents retain their own prior turns during LLM replay.

Previously, ``ag2.network.views.builtin._to_events`` projected a participant's own
envelopes as bare ``ModelMessage`` objects. Because ``is_conversational(ModelMessage(...))``
is ``False`` (and ``ConversationPolicy`` only retains ``ModelResponse``), ``Agent.ask``
silently dropped every projected self-turn before invoking the LLM.
"""

from __future__ import annotations

import asyncio

import pytest

from ag2 import Agent, Middleware
from ag2.assembly import AssemblerMiddleware
from ag2.events import ModelMessage, ModelRequest, ModelResponse, TextInput, is_conversational
from ag2.knowledge import MemoryKnowledgeStore
from ag2.network import (
    DISCUSSION_TYPE,
    EV_TEXT,
    Hub,
    HubClient,
    LocalLink,
    Passport,
    Resume,
    default_render_envelope,
)
from ag2.network.views import (
    FullTranscript,
    NamedTranscript,
    NamedWindowedSummary,
    WindowedSummary,
)
from ag2.policies import ConversationPolicy
from ag2.testing import TestConfig, TrackingConfig

from ._helpers import text_envelope, two_party_metadata


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "view",
    [
        FullTranscript(),
        WindowedSummary(recent_n=10),
        NamedTranscript(),
        NamedWindowedSummary(recent_n=10),
    ],
)
async def test_builtin_views_project_self_turns_as_conversational_model_responses(view) -> None:
    """Every built-in view must emit self-envelopes as conversational ModelResponse events."""
    metadata = two_party_metadata("alice", "bob")
    wal = [
        text_envelope("alice", "bob", "hi bob"),
        text_envelope("bob", "alice", "hi alice"),
    ]
    projected = await view.project(
        wal,
        participant_id="bob",
        channel=metadata,
        render_envelope=default_render_envelope,
    )

    assert len(projected) == 2
    assert isinstance(projected[0], ModelRequest)
    assert isinstance(projected[1], ModelResponse)
    assert projected[1].content == "hi alice"
    assert is_conversational(projected[1]) is True


@pytest.mark.asyncio
async def test_network_agent_receives_own_prior_turns_in_llm_replay() -> None:
    """End-to-end: in a multi-turn discussion channel, an agent's LLM call must
    receive its own prior replies interleaved with peer messages — both under
    default Agent.ask replay and with explicit ConversationPolicy.
    """
    store = MemoryKnowledgeStore()
    hub = await Hub.open(store, ttl_sweep_interval=0, expectation_sweep_interval=0)
    link = LocalLink(hub)

    try:
        human = await HubClient(link, hub=hub).register_human(Passport(name="human"))

        alice_track = TrackingConfig(TestConfig("alice-r0", "alice-r1"))
        bob_track = TrackingConfig(TestConfig("bob-r0", "bob-r1"))

        alice_agent = Agent(
            "alice",
            "You are Alice.",
            config=alice_track,
            middleware=[Middleware(AssemblerMiddleware, policies=[ConversationPolicy()])],
        )
        bob_agent = Agent("bob", "You are Bob.", config=bob_track)

        alice = await HubClient(link, hub=hub).register(alice_agent, Passport(name="alice"), resume=Resume())
        bob = await HubClient(link, hub=hub).register(bob_agent, Passport(name="bob"), resume=Resume())

        ch = await human.open(type=DISCUSSION_TYPE, target=[alice.agent_id, bob.agent_id])

        # Round 0: human -> alice -> bob
        await human.send(ch.channel_id, "human-r0")
        for _ in range(100):
            texts = [e for e in await hub.read_wal(ch.channel_id) if e.event_type == EV_TEXT]
            if len(texts) >= 3:
                break
            await asyncio.sleep(0.02)

        # Round 1: human -> alice -> bob
        await human.send(ch.channel_id, "human-r1")
        for _ in range(100):
            texts = [e for e in await hub.read_wal(ch.channel_id) if e.event_type == EV_TEXT]
            if len(texts) >= 6:
                break
            await asyncio.sleep(0.02)

        assert len(alice_track.calls) == 2
        assert len(bob_track.calls) == 2

        # Alice's 2nd call MUST contain her own prior reply ("alice-r0") as ModelResponse!
        alice_call2_msgs = alice_track.calls[1].messages
        alice_self_turns = [m for m in alice_call2_msgs if isinstance(m, ModelResponse)]
        assert [m.content for m in alice_self_turns] == ["alice-r0"]

        # Bob's 2nd call MUST contain his own prior reply ("bob-r0") as ModelResponse!
        bob_call2_msgs = bob_track.calls[1].messages
        bob_self_turns = [m for m in bob_call2_msgs if isinstance(m, ModelResponse)]
        assert [m.content for m in bob_self_turns] == ["bob-r0"]

        # Verify exact chronological interleaving seen by Alice on round 1:
        assert alice_call2_msgs == (
            ModelRequest([TextInput("[human]: human-r0")]),
            ModelResponse(ModelMessage("alice-r0")),
            ModelRequest([TextInput("[bob]: bob-r0")]),
            ModelRequest([TextInput("[human]: human-r1")]),
        )
    finally:
        await hub.close()
