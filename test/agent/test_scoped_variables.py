# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from typing import Annotated

import pytest
from dirty_equals import IsList, IsPartialDict

from ag2 import Agent, Context, Scope, ScopeError, ScopedValue, Variable
from ag2.events import TaskCompleted, TaskFailed, ToolCallEvent
from ag2.testing import TestConfig, TrackingConfig


async def contribute(who: str, ctx: Context) -> str:
    """Contribute to a shared variable while updating independent copied values."""
    assert "secret" not in ctx.variables
    assert "ag:private" not in ctx.variables
    async with ctx.dependencies["findings_lock"]:
        findings = ctx.variables["findings"]
        findings.append(who)
        ctx.variables["findings"] = [*findings, f"{who}-rebound"]
    ctx.variables["depth"] += 1
    ctx.variables["nested"]["n"] += 1
    return str(ctx.variables["depth"])


def collector(name: str) -> Agent:
    return Agent(
        name,
        config=TestConfig(
            ToolCallEvent(name="contribute", arguments=f'{{"who": "{name}"}}'),
            "done",
        ),
        tools=[contribute],
    )


async def inject_findings(findings: Annotated[list[str], Variable("findings")]) -> str:
    """Mutate the directly injected shared value, including an initially empty list."""
    findings.append("injected")
    return "done"


@pytest.mark.asyncio
class TestScopedVariables:
    async def test_parallel_children_share_rebindings_and_isolate_copied_and_local(self) -> None:
        alpha, beta = collector("alpha"), collector("beta")
        root = Agent(
            "root",
            config=TestConfig(
                [
                    ToolCallEvent(name="task_alpha", arguments='{"objective": "contribute"}'),
                    ToolCallEvent(name="task_beta", arguments='{"objective": "contribute"}'),
                ],
                "done",
            ),
            tools=[alpha.as_tool(description="Contribute"), beta.as_tool(description="Contribute")],
            dependencies={"findings_lock": asyncio.Lock()},
            variables={
                "findings": ScopedValue([], scope=Scope.SHARED),
                "depth": 0,
                "nested": {"n": 0},
                "secret": ScopedValue("root only", scope=Scope.LOCAL),
                "ag:private": "control",
            },
        )

        reply = await root.ask("start")

        # A worker can fail after mutating the shared list and the parent can still answer.
        events = await reply.history.get_events()
        assert sorted(event.agent_name for event in events if isinstance(event, TaskCompleted)) == ["alpha", "beta"]
        assert dict(reply.context.variables) == IsPartialDict({
            "findings": IsList("alpha", "alpha-rebound", "beta", "beta-rebound", check_order=False),
            "nested": {"n": 0},
            "depth": 0,
            "secret": "root only",
        })

    async def test_variable_injection_returns_the_mutable_shared_value(self) -> None:
        child = Agent(
            "child",
            config=TestConfig(ToolCallEvent(name="inject_findings", arguments="{}"), "done"),
            tools=[inject_findings],
        )
        root = Agent(
            "root",
            config=TestConfig(ToolCallEvent(name="task_child", arguments='{"objective":"work"}'), "done"),
            tools=[child.as_tool(description="Work")],
            variables={"findings": ScopedValue([], scope=Scope.SHARED)},
        )
        reply = await root.ask("start")
        assert dict(reply.context.variables) == IsPartialDict({"findings": ["injected"]})

    async def test_child_cannot_introduce_a_new_shared_name(self) -> None:
        config = TrackingConfig(TestConfig("unused"))
        child = Agent("child", config=config, variables={"new": ScopedValue({}, scope=Scope.SHARED)})
        root = Agent(
            "root",
            config=TestConfig(ToolCallEvent(name="task_child", arguments='{"objective":"work"}'), "done"),
            tools=[child.as_tool(description="Work")],
        )

        reply = await root.ask("start")

        [failure] = [event for event in await reply.history.get_events() if isinstance(event, TaskFailed)]
        assert failure.agent_name == "child"
        assert isinstance(failure.error, ScopeError)
        assert config.calls == []

    async def test_independent_roots_do_not_share_mutable_defaults(self) -> None:
        root = Agent("root", config=TestConfig("done"), variables={"kv": ScopedValue({}, scope=Scope.SHARED)})

        first = await root.ask("start")
        first.context.variables["kv"]["first"] = 1
        second = await root.ask("start")

        assert dict(first.context.variables) == IsPartialDict({"kv": {"first": 1}})
        assert dict(second.context.variables) == IsPartialDict({"kv": {}})
