# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from ag2 import Agent
from ag2.events import ToolCallEvent, ToolResultEvent, ToolResultsEvent
from ag2.extensions.compaction_verifier import Action, Boundary, Environment, ReplayEnvironment, ReplayMismatchError
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.tool import Tool

from ._helpers import Sessions, World, action, fetch


@dataclass
class Notebook:
    pages: list[int] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def page(self, n: int) -> str:
        self.pages.append(n + 1)
        return "ok"

    async def note(self, text: str) -> str:
        self.notes.append(text)
        return "ok"

    def tools(self) -> dict[str, Callable[..., object]]:
        return {"page": self.page, "note": self.note}


def test_replay_environment_satisfies_the_protocol(environment: ReplayEnvironment) -> None:
    assert isinstance(environment, Environment)
    # Third-party implementations need only restore(), not the protocol's __deprecated__ marker.
    assert isinstance(SimpleNamespace(restore=environment.restore), Environment)


@pytest.mark.asyncio
class TestReplayEnvironment:
    async def test_restore_binds_tools_to_fresh_state(
        self, boundary: Boundary, environment: ReplayEnvironment, sessions: Sessions
    ) -> None:
        tools = await environment.restore(boundary.prefix)
        await environment.restore(boundary.prefix)
        first, second = sessions.worlds
        assert first is not second
        assert first == second == World(logins=1, fetched=["a"])
        assert all(isinstance(t, Tool) for t in tools)
        assert [t.name for t in tools] == ["login", "fetch"]

        call = fetch("b", "next")
        config = TrackingConfig(TestConfig(call, "done"))
        reply = await Agent("worker", config=config).resume(*boundary.context, tools=tools)

        assert reply.body == "done"
        start, follow_up = config.calls
        assert start.messages == boundary.context
        results = follow_up.messages[-1]
        assert isinstance(results, ToolResultsEvent)
        assert results == ToolResultsEvent([ToolResultEvent.from_call(call, "value of b")])
        (result,) = results.results
        assert type(result) is ToolResultEvent
        assert not result.result.final
        assert first == World(logins=1, fetched=["a", "b"])
        assert second == World(logins=1, fetched=["a"])

    @pytest.mark.parametrize(
        "failure",
        [
            action(fetch("a", "bad", token="wrong"), "PermissionError"),
            action(ToolCallEvent("teleport", id="missing"), "ToolNotFoundError"),
            action(ToolCallEvent("fetch", arguments="{", id="invalid"), "JSONDecodeError"),
        ],
    )
    async def test_repeated_failures_do_not_prevent_later_replay(
        self, failure: Action, environment: ReplayEnvironment, sessions: Sessions
    ) -> None:
        await environment.restore([failure, action(fetch("b", "next"))])

        assert sessions.worlds == [World(fetched=["b"])]

    @pytest.mark.parametrize(
        ("recorded", "reason"),
        [
            (action(fetch("a", "bad", token="wrong")), "succeeded but raised PermissionError"),
            (action(fetch("a", "ok"), "PermissionError"), "failed but succeeded"),
            (action(ToolCallEvent("teleport", id="missing")), "no function for recorded call"),
        ],
    )
    async def test_changed_outcomes_abort_replay(
        self, environment: ReplayEnvironment, recorded: Action, reason: str
    ) -> None:
        with pytest.raises(ReplayMismatchError, match=reason) as error:
            await environment.restore([recorded])

        assert recorded.signature in str(error.value)

    async def test_replay_coerces_arguments_and_awaits_async_tools(self) -> None:
        notebook = Notebook()
        environment = ReplayEnvironment(notebook.tools)

        await environment.restore([
            action(ToolCallEvent("page", arguments='{"n": "2"}', id="1")),
            action(ToolCallEvent("note", arguments='{"text": "hi"}', id="2")),
        ])

        assert notebook == Notebook(pages=[3], notes=["hi"])
