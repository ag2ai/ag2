# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""End-to-end A2UI REST/SSE round-trips over in-process HTTP.

Unlike ``test_rest.py`` (which uses Starlette's synchronous ``TestClient``),
these tests drive the ASGI app through an async ``httpx`` client.
"""

import json

import pytest

from ag2 import Agent
from ag2.a2ui import A2UIServer, a2ui_action
from ag2.a2ui._types import UpdateDataModelMessage
from ag2.a2ui.transports import RestTransport
from ag2.events import ModelMessage, ModelRequest, ModelResponse, TextInput
from ag2.testing import TestConfig, TrackingConfig

from .._helpers import A2UI_RESPONSE, CATALOG, click, post_jsonl, rest_client

pytestmark = pytest.mark.asyncio


class TestE2EJsonl:
    async def test_single_turn_streams_prose_then_surface(self) -> None:
        agent = Agent(name="ui", config=TestConfig(A2UI_RESPONSE))
        app = A2UIServer(agent, transport=RestTransport(encoding="jsonl"))

        async with rest_client(app) as client:
            resp = await client.post("/a2ui", json={"messages": [{"role": "user", "content": "show ui"}]})

        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/x-ndjson")
        lines = [json.loads(line) for line in resp.text.splitlines() if line]
        assert lines == [
            {"text": "Here is your UI."},
            {"version": "v0.9", "createSurface": {"surfaceId": "s1", "catalogId": CATALOG}},
        ]

    async def test_plain_text_emits_no_surface_frame(self) -> None:
        agent = Agent(name="ui", config=TestConfig("Just text."))
        app = A2UIServer(agent, transport=RestTransport(encoding="jsonl"), validate_responses=False)

        lines = await post_jsonl(app, {"messages": [{"role": "user", "content": "hi"}]})

        assert lines == [{"text": "Just text."}]

    async def test_missing_config_is_reported_in_an_error_frame(self) -> None:
        app = A2UIServer(Agent("ui", config=None), transport=RestTransport(encoding="jsonl"), validate_responses=False)
        frames = await post_jsonl(app, {"messages": [{"role": "user", "content": "hi"}]})

        assert frames == [{"error": "Agent.config is not set; cannot serve over REST"}]

    async def test_malformed_body_returns_400(self) -> None:
        agent = Agent(name="ui", config=TestConfig(A2UI_RESPONSE))
        app = A2UIServer(agent, transport=RestTransport(encoding="jsonl"))

        async with rest_client(app) as client:
            resp = await client.post("/a2ui", content=b"{not json")

        assert resp.status_code == 400
        assert "error" in resp.json()


async def test_sse_single_turn_streams_text_message_done() -> None:
    agent = Agent(name="ui", config=TestConfig(A2UI_RESPONSE))
    app = A2UIServer(agent, transport=RestTransport(encoding="sse"))

    async with rest_client(app) as client:
        resp = await client.post("/a2ui", json={"messages": [{"role": "user", "content": "show ui"}]})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    body = resp.text
    assert "event: text" in body
    assert '"text": "Here is your UI."' in body
    assert '"createSurface"' in body
    assert "event: done" in body


async def test_action_round_trip_client_click_executes_server_action() -> None:
    clicked: list[str] = []

    @a2ui_action(description="Add the item to the cart")
    def add_to_basket(good_id: str) -> UpdateDataModelMessage:
        clicked.append(good_id)
        return {"updateDataModel": {"surfaceId": "cart", "path": "/count", "value": 1}}

    tracking = TrackingConfig(TestConfig("AGENT SHOULD NOT RUN"))
    agent = Agent(name="ui", config=tracking)
    app = A2UIServer(
        agent, actions=[add_to_basket], transport=RestTransport(encoding="jsonl"), validate_responses=False
    )

    lines = await post_jsonl(app, {"messages": [], "a2ui": [click("add_to_basket", {"good_id": "G1"})]})

    assert clicked == ["G1"]
    assert tracking.calls == []
    assert lines == [{"version": "v0.9", "updateDataModel": {"surfaceId": "cart", "path": "/count", "value": 1}}]


async def test_stateless_client_resends_history_each_turn() -> None:
    tracking = TrackingConfig(TestConfig("ack"))
    agent = Agent(name="ui", config=tracking)
    app = A2UIServer(agent, transport=RestTransport(encoding="jsonl"), validate_responses=False)

    lines = await post_jsonl(
        app,
        {
            "messages": [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "ack"},
                {"role": "user", "content": "second"},
            ]
        },
    )

    assert lines == [{"text": "ack"}]
    [call] = tracking.calls
    assert call.messages == (
        ModelRequest([TextInput("first")]),
        ModelResponse(ModelMessage("ack")),
        ModelRequest([TextInput("second")]),
    )
