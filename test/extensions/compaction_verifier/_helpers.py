# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Callable
from dataclasses import dataclass, field

from ag2 import Agent, MemoryStream, tool
from ag2.events import BaseEvent, ModelRequest, ToolCallEvent
from ag2.extensions.compaction_verifier import Action, call_signature
from ag2.testing import TestConfig, TrackingConfig

ITEMS = "abcdefgh"
TOKEN = "tok-7f3a"


@dataclass
class World:
    """The state of one deterministic login-and-fetch session."""

    items: str = ITEMS
    logins: int = 0
    fetched: list[str] = field(default_factory=list)

    def login(self, user: str) -> str:
        self.logins += 1
        return TOKEN

    def fetch(self, token: str, item: str) -> str:
        if token != TOKEN:
            raise PermissionError("invalid session token")
        if len(item) != 1 or item not in self.items:
            raise KeyError(item)
        self.fetched.append(item)
        return f"value of {item}"


@dataclass
class Sessions:
    """Keep the independent sessions created by ReplayEnvironment observable."""

    items: str = ITEMS
    worlds: list[World] = field(default_factory=list)

    def __call__(self) -> dict[str, Callable[..., str]]:
        world = World(self.items)
        self.worlds.append(world)
        return {"login": world.login, "fetch": world.fetch}


def login(call_id: str = "rec-0") -> ToolCallEvent:
    return ToolCallEvent("login", arguments='{"user": "ada"}', id=call_id)


def fetch(item: str, call_id: str, *, token: str = TOKEN) -> ToolCallEvent:
    return ToolCallEvent("fetch", arguments=json.dumps({"token": token, "item": item}), id=call_id)


def action(call: ToolCallEvent, error: str | None = None) -> Action:
    return Action(
        call.id, call.name, call.arguments, call_signature(call.name, call.arguments), error is not None, error
    )


async def record_trajectory(fetches: int = 6, *, ollama_ids: bool = False, one_round: bool = False) -> list[BaseEvent]:
    """Record actual tool rounds. Some providers restart call IDs for every response."""
    calls = [login("call_0" if ollama_ids else "rec-0")]
    calls.extend(fetch(item, "call_0" if ollama_ids else f"rec-{i}") for i, item in enumerate(ITEMS[:fetches], 1))
    config = TestConfig(calls, "done") if one_round else TestConfig(*calls, "done")
    return await record(config)


async def record(script: TestConfig) -> list[BaseEvent]:
    config = TrackingConfig(script)
    stream = MemoryStream()
    world = World()
    agent = Agent("recorder", config=config, tools=[tool(world.login), tool(world.fetch)])
    await agent.ask("Fetch the items.", stream=stream)
    (request,) = config.calls[0].messages
    assert isinstance(request, ModelRequest)
    assert request == ModelRequest.ensure_request(["Fetch the items."])
    assert request.origin == "user" and request.starts_turn
    return list(await stream.history.get_events())
