# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""A2A extension negotiation, from client configuration to per-request SDK state."""

from functools import partial

import httpx
import pytest
from a2a.server.agent_execution import RequestContext
from a2a.server.events import EventQueue
from a2a.types import AgentCard
from dirty_equals import IsPartialDict

from ag2 import Agent
from ag2.a2a import A2AConfig, A2AServer
from ag2.a2a.extension import EXTENSION_URI
from ag2.a2a.testing import make_test_client_factory
from ag2.a2ui._types import A2UIVersion
from ag2.a2ui.a2a import A2UIAgentExecutor, get_a2ui_agent_extension, get_activated_extensions
from ag2.a2ui.constants import A2UI_EXTENSION_URI_BY_VERSION
from ag2.testing import TestConfig

A2UI_URI = A2UI_EXTENSION_URI_BY_VERSION["v0.9"]
OTHER_URI = "urn:example:unrelated:v1"


class _Recorder(A2UIAgentExecutor):
    """Observe both the incoming header and the activation left by the real executor."""

    def __init__(self, agent: Agent, version: A2UIVersion) -> None:
        super().__init__(agent, protocol_version=version)
        self.negotiations: list[tuple[set[str], list[str]]] = []

    async def execute(self, request_context: RequestContext, event_queue: EventQueue) -> None:
        await super().execute(request_context, event_queue)
        self.negotiations.append((set(request_context.requested_extensions), get_activated_extensions(request_context)))


async def _advertise(card: AgentCard, *, version: A2UIVersion) -> AgentCard:
    card.capabilities.extensions.append(get_a2ui_agent_extension(version=version))
    return card


@pytest.mark.asyncio
async def test_the_client_can_discover_the_a2ui_extension_on_the_card() -> None:
    agent = Agent("ui-server", config=TestConfig("ok"))
    server = A2AServer(agent, executor=A2UIAgentExecutor(agent), card_modifier=partial(_advertise, version="v0.9"))
    async with make_test_client_factory(server)() as http:
        response = await http.get("/.well-known/agent-card.json")

    assert response.status_code == 200
    assert response.json()["capabilities"] == IsPartialDict({
        "extensions": [IsPartialDict({"uri": EXTENSION_URI}), IsPartialDict({"uri": A2UI_URI})],
    })


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("version", "requested", "activated"),
    [
        ("v0.9", [], []),
        ("v0.9", [OTHER_URI], []),
        ("v1.0", [A2UI_URI], []),
        *[(version, [uri], [uri]) for version, uri in A2UI_EXTENSION_URI_BY_VERSION.items()],
    ],
)
async def test_extension_is_negotiated_on_each_turn(
    version: A2UIVersion, requested: list[str], activated: list[str]
) -> None:
    agent = Agent("ui-server", config=TestConfig("ok"))
    recorder = _Recorder(agent, version)
    server = A2AServer(agent, executor=recorder, card_modifier=partial(_advertise, version=version))
    # Use the wire header: A2AConfig.extensions rejects unadvertised URIs before they reach the server.
    factory = partial(
        httpx.AsyncClient,
        transport=httpx.ASGITransport(app=server.build_jsonrpc(url="http://test")),
        base_url="http://test",
        headers={"A2A-Extensions": ",".join(requested)} if requested else {},
    )
    client = Agent("client", config=A2AConfig(card_url="http://test", httpx_client_factory=factory, streaming=False))

    first = await client.ask("show me a form")
    second = await first.ask("and another")

    assert first.body == second.body == "ok"
    assert recorder.negotiations == [(set(requested), activated), (set(requested), activated)]
