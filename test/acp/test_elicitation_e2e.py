# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Exercise elicitation capability negotiation and routing over real SDK connections."""

from collections.abc import Iterator
from functools import partial

import pytest
from acp import schema

from ag2 import Agent
from ag2.acp.testing import FAKE_SESSION_ID, ACPTurn, FakeACPConnection, ScriptedElicitation, duplex_acp_config
from ag2.events import HumanInputRequest

AUTH_URL = "https://example.com/authorize"


def _authorization_turn(calls: list[schema.ClientCapabilities | None]) -> Iterator[ACPTurn]:
    # The script is consumed at prompt time, after initialize crossed the wire.
    [caps] = calls
    if caps is None or caps.elicitation is None:
        yield ACPTurn()
        return
    mode = schema.ElicitationUrlSessionMode(session_id=FAKE_SESSION_ID, elicitation_id="elicit-1", url=AUTH_URL)
    yield ACPTurn(elicitations=[ScriptedElicitation(message="Authorize the test", mode=mode)])


def _answer(prompts: list[str], event: HumanInputRequest) -> str:
    prompts.append(event.content)
    return "yes"


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["ask", "decline"])
async def test_agent_only_asks_when_elicitation_is_advertised(policy: str) -> None:
    prompts: list[str] = []
    calls: list[schema.ClientCapabilities | None] = []
    responses: list[schema.CreateElicitationResponse] = []
    agent = partial(
        FakeACPConnection,
        turns=_authorization_turn(calls),
        initialize_calls=calls,
        elicitation_responses=responses,
    )
    async with duplex_acp_config(agent, elicitation_policy=policy) as cfg:
        await Agent("acp", config=cfg, hitl_hook=partial(_answer, prompts)).ask("do the thing")

    [caps] = calls
    assert (caps is not None and caps.elicitation is not None) == (policy == "ask")
    if policy == "ask":
        [response] = responses
        assert response.action == "accept"
        [prompt] = prompts
        assert AUTH_URL in prompt
    else:
        assert responses == []
        assert prompts == []
