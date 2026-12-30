# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Annotated

import pytest
from pydantic import ValidationError

from ag2 import Agent, Context, Depends, Inject, Toolkit
from ag2.events import ToolCallEvent, ToolResultEvent, ToolResultsEvent
from ag2.testing import TestConfig, TrackingConfig


def original() -> str:
    return "original"


def replacement() -> str:
    return "replacement"


def read_dependency(dep: Annotated[str, Depends(original)]) -> str:
    return dep


@pytest.mark.asyncio
class TestToolDependencies:
    async def test_caller_dependencies_override_and_extend_agent_defaults(self) -> None:
        seen: list[tuple[object, object, object]] = []

        def record(ctx: Context) -> str:
            deps = ctx.dependencies
            seen.append((deps["agent"], deps["caller"], deps["shared"]))
            return "done"

        configured, supplied = object(), object()
        agent = Agent(
            "test",
            config=TestConfig(ToolCallEvent(name="record"), "done"),
            tools=[record],
            dependencies={"agent": configured, "shared": "default"},
        )

        await agent.ask("Hi!", dependencies={"caller": supplied, "shared": "override"})

        assert seen == [(configured, supplied, "override")]

    async def test_inject_by_parameter_name_alias_and_default(self) -> None:
        seen: list[tuple[object, object, int]] = []

        def record(
            dep: Annotated[object, Inject()],
            alias: Annotated[object, Inject("other")],
            missing: Annotated[int, Inject(default=1)],
        ) -> str:
            seen.append((dep, alias, missing))
            return "done"

        first, second = object(), object()
        agent = Agent(
            "test",
            config=TestConfig(ToolCallEvent(name="record"), "done"),
            tools=[record],
            dependencies={"dep": first, "other": second},
        )

        await agent.ask("Hi!")

        assert seen == [(first, second, 1)]

    async def test_missing_required_injection(self) -> None:
        def required(dep: Annotated[str, Inject()]) -> str:
            return dep

        agent = Agent("test", config=TestConfig(ToolCallEvent(name="required"), "done"), tools=[required])

        with pytest.raises(ValidationError, match="dep"):
            await agent.ask("Hi!")

    @pytest.mark.parametrize("toolkit", [False, True], ids=["direct", "toolkit"])
    async def test_depends_override(self, toolkit: bool) -> None:
        call = ToolCallEvent(name="read_dependency")
        config = TrackingConfig(TestConfig(call, "done"))
        if toolkit:
            agent = Agent("test", config=config)
            agent.add_tool(Toolkit(read_dependency))
        else:
            agent = Agent("test", config=config, tools=[read_dependency])
        agent.dependency_provider.override(original, replacement)

        await agent.ask("Hi!")

        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "replacement")])
