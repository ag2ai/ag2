# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from ag2 import Agent, MemoryStream
from ag2.a2ui import A2UIClientEvent
from ag2.a2ui.incoming import A2UIIncomingActionResult, parse_incoming_interactions
from ag2.a2ui.middleware import A2UIInboundMiddleware
from ag2.testing import TestConfig

from ._helpers import click


def test_client_event_action_round_trips_as_json() -> None:
    [action] = parse_incoming_interactions([click("confirm", {"id": 1})])
    original = A2UIClientEvent(action)
    restored = A2UIClientEvent.from_dict(json.loads(json.dumps(original.to_dict())))
    assert restored == original


@pytest.mark.asyncio
async def test_inbound_middleware_emits_client_event_per_interaction() -> None:
    interactions = parse_incoming_interactions([click("confirm", {"id": 1}), click("cancel", {"id": 2})])
    assert [item.action.name for item in interactions if isinstance(item, A2UIIncomingActionResult)] == [
        "confirm",
        "cancel",
    ]
    agent = Agent("ui", config=TestConfig("Confirmed."))

    reply = await agent.ask(
        "act", stream=MemoryStream(persist_all=True), middleware=[A2UIInboundMiddleware(interactions)]
    )

    assert await reply.history.where(A2UIClientEvent).all() == [A2UIClientEvent(item) for item in interactions]
