# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Generator
from datetime import UTC, datetime
from typing import Annotated

import httpx
import pytest
from pydantic import BaseModel

from ag2 import Agent, Context, Depends, Inject, Scope, ScopedValue, Variable
from ag2.a2ui import A2UIAction, A2UIServer, a2ui_action
from ag2.a2ui._types import A2UIVersion, JsonObject
from ag2.a2ui.transports import RestTransport
from ag2.testing import TestConfig

from ._helpers import click, rest_client

pytestmark = pytest.mark.asyncio


class Database:
    """A stand-in for an injected backend resource (e.g. a DB connection)."""

    def __init__(self) -> None:
        self.added: list[str] = []

    def add(self, good_id: str) -> int:
        self.added.append(good_id)
        return len(self.added)


@pytest.fixture
def agent() -> Agent:
    return Agent("ui", config=TestConfig("AGENT SHOULD NOT RUN"))


def _server(agent: Agent, action: A2UIAction, *, version: A2UIVersion = "v0.9") -> A2UIServer:
    return A2UIServer(
        agent,
        actions=[action],
        protocol_version=version,
        transport=RestTransport(encoding="jsonl"),
        validate_responses=False,
    )


async def _post_click(agent: Agent, action: A2UIAction, context: JsonObject) -> httpx.Response:
    body = {"messages": [], "a2ui": [click(action.action.name, context)]}
    async with rest_client(_server(agent, action)) as client:
        response = await client.post("/a2ui", json=body)
    assert response.status_code == 200
    return response


async def test_depends_injects_into_server_action(agent: Agent) -> None:
    db = Database()

    def get_db() -> Database:
        return db

    @a2ui_action(description="Add the item to the cart")
    async def add_to_cart(good_id: str, database: Annotated[Database, Depends(get_db)]) -> JsonObject:
        count = database.add(good_id)
        return {"updateDataModel": {"surfaceId": "cart", "path": "/count", "value": count}}

    resp = await _post_click(agent, add_to_cart, {"good_id": "G1"})

    assert db.added == ["G1"]
    assert resp.json() == {"version": "v0.9", "updateDataModel": {"surfaceId": "cart", "path": "/count", "value": 1}}


async def test_dependency_override_swaps_implementation(agent: Agent) -> None:
    def get_db() -> Database:
        raise RuntimeError("the real database is unavailable under test")

    stub = Database()

    def get_stub_db() -> Database:
        return stub

    @a2ui_action
    async def add_to_cart(good_id: str, database: Annotated[Database, Depends(get_db)]) -> JsonObject:
        database.add(good_id)
        return {"ok": True}

    agent.dependency_provider.override(get_db, get_stub_db)

    resp = await _post_click(agent, add_to_cart, {"good_id": "G2"})

    assert resp.text == ""
    assert stub.added == ["G2"]


async def test_inject_resolves_agent_dependency() -> None:
    store = Database()

    @a2ui_action
    async def add_to_cart(good_id: str, database: Annotated[Database, Inject("db")]) -> JsonObject:
        database.add(good_id)
        return {"ok": True}

    agent = Agent(name="ui", config=TestConfig("AGENT SHOULD NOT RUN"), dependencies={"db": store})

    resp = await _post_click(agent, add_to_cart, {"good_id": "G3"})

    assert resp.text == ""
    assert store.added == ["G3"]


async def test_serializer_coerces_context_values(agent: Agent) -> None:
    captured: list[int] = []

    @a2ui_action
    async def set_qty(qty: int) -> JsonObject:
        captured.append(qty)
        return {"ok": True}

    resp = await _post_click(agent, set_qty, {"qty": "3"})

    assert resp.text == ""
    [qty] = captured
    assert qty == 3
    assert type(qty) is int


async def test_sync_handler_runs_with_injected_dependency(agent: Agent) -> None:
    # A plain (sync) @a2ui_action is run in a worker thread; DI still resolves.
    db = Database()

    def get_db() -> Database:
        return db

    @a2ui_action
    def add_to_cart(good_id: str, database: Annotated[Database, Depends(get_db)]) -> JsonObject:
        count = database.add(good_id)
        return {"updateDataModel": {"surfaceId": "cart", "path": "/count", "value": count}}

    resp = await _post_click(agent, add_to_cart, {"good_id": "G5"})

    assert db.added == ["G5"]
    assert resp.json() == {"version": "v0.9", "updateDataModel": {"surfaceId": "cart", "path": "/count", "value": 1}}


async def test_variable_injects_into_server_action() -> None:
    # A context Variable resolves into a server action exactly like a tool's:
    # the action's context carries the agent's variables merged with the turn's.
    captured: list[int] = []

    @a2ui_action
    async def show_count(count: Annotated[int, Variable("count")]) -> JsonObject:
        captured.append(count)
        return {"ok": True}

    agent = Agent(
        name="ui",
        config=TestConfig("AGENT SHOULD NOT RUN"),
        variables={"count": ScopedValue(5, Scope.LOCAL)},
    )

    resp = await _post_click(agent, show_count, {})

    assert resp.text == ""
    assert captured == [5]


async def test_context_injected_into_server_action() -> None:
    # `ctx: Context` injects the live ConversationContext, carrying the merged
    # variables and the agent's dependencies — the same surface a tool sees.
    seen: list[dict[str, object]] = []

    @a2ui_action
    async def inspect_ctx(ctx: Context) -> JsonObject:
        seen.append({"vars": dict(ctx.variables), "deps": dict(ctx.dependencies)})
        return {"ok": True}

    store = Database()
    agent = Agent(
        name="ui",
        config=TestConfig("AGENT SHOULD NOT RUN"),
        variables={"count": 7},
        dependencies={"db": store},
    )

    resp = await _post_click(agent, inspect_ctx, {})

    assert resp.text == ""
    assert seen == [{"vars": {"count": 7}, "deps": {"db": store}}]


async def test_handler_result_is_serialized_for_wire(agent: Agent) -> None:
    # A handler may return a message whose value is a non-JSON-native object
    # (here a datetime). It must be coerced through the serializer before the
    # wire, mirroring how a tool result is encoded — not crash json.dumps.
    when = datetime(2026, 6, 23, 12, 0, tzinfo=UTC)

    @a2ui_action
    async def stamp() -> dict[str, object]:
        return {"updateDataModel": {"surfaceId": "s1", "path": "/at", "value": when}}

    resp = await _post_click(agent, stamp, {})

    assert resp.json() == {
        "version": "v0.9",
        "updateDataModel": {"surfaceId": "s1", "path": "/at", "value": "2026-06-23T12:00:00Z"},
    }


async def test_function_response_value_is_serialized(agent: Agent) -> None:
    # When the renderer calls the action as a v1.0 function, a handler returning a
    # Pydantic model must be coerced to JSON for the agentFunctionResponse value —
    # not passed raw to json.dumps.
    class Receipt(BaseModel):
        order_id: str
        total: float

    @a2ui_action
    async def checkout() -> Receipt:
        return Receipt(order_id="O1", total=9.5)

    app = _server(agent, checkout, version="v1.0")

    body = {
        "messages": [],
        "a2ui": [
            {
                "version": "1.0",
                "callAgentFunction": {
                    "surfaceId": "s1",
                    "functionCallId": "a1",
                    "callFunction": {"@call": "checkout"},
                },
            }
        ],
    }
    async with rest_client(app) as client:
        resp = await client.post("/a2ui", json=body)

    assert resp.status_code == 200
    assert resp.json() == {
        "version": "1.0",
        "agentFunctionResponse": {"functionCallId": "a1", "value": {"order_id": "O1", "total": 9.5}},
    }


async def test_generator_dependency_is_set_up_and_torn_down(agent: Agent) -> None:
    events: list[str] = []

    def get_session() -> Generator[Database]:
        events.append("open")
        session = Database()
        try:
            yield session
        finally:
            events.append("close")

    @a2ui_action
    async def add_to_cart(good_id: str, session: Annotated[Database, Depends(get_session)]) -> JsonObject:
        session.add(good_id)
        events.append(f"used:{session.added}")
        return {"ok": True}

    resp = await _post_click(agent, add_to_cart, {"good_id": "G4"})

    assert resp.text == ""
    assert events == ["open", "used:['G4']", "close"]


async def test_call_agent_function_is_unanswered_before_v1_0() -> None:
    called: list[str] = []

    @a2ui_action(description="Check a provider")
    def verify_provider(provider_id: str) -> JsonObject:
        called.append(provider_id)
        return {"valid": True}

    app = _server(Agent(name="ui", config=TestConfig("ok")), verify_provider)
    body = {
        "messages": [],
        "a2ui": [
            {
                "version": "v0.9",
                "callAgentFunction": {
                    "surfaceId": "s1",
                    "functionCallId": "fc-1",
                    "callFunction": {"@call": "verify_provider", "args": {"provider_id": "PRV-1"}},
                },
            }
        ],
    }

    async with rest_client(app) as client:
        resp = await client.post("/a2ui", json=body)

    assert resp.status_code == 200
    assert resp.json() == {"text": "ok"}
    assert "agentFunctionResponse" not in resp.text
    assert called == []
