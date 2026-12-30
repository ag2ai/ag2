# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent, tool
from ag2.events import HumanInputRequest, ToolCallEvent
from ag2.middleware import approval_required
from ag2.testing import TestConfig
from ag2.tools.final import FunctionTool


class Human:
    def __init__(self, **answers: str) -> None:
        self.answers = answers
        self.asked: list[str] = []

    def __call__(self, event: HumanInputRequest) -> str:
        self.asked.append(event.content)
        return self.answers[event.content]


@pytest.fixture
def executed() -> list[str]:
    return []


@pytest.fixture
def tools(executed: list[str]) -> dict[str, FunctionTool]:
    def deploy() -> str:
        executed.append("deploy")
        return "deployed"

    def read_logs() -> str:
        executed.append("read_logs")
        return "logs"

    def purge_cache() -> str:
        executed.append("purge_cache")
        return "purged"

    return {
        fn.__name__: tool(fn, middleware=[approval_required("{tool_name}")]) for fn in (deploy, read_logs, purge_cache)
    }


def delegate() -> ToolCallEvent:
    return ToolCallEvent("task_sub", arguments='{"objective": "do it"}')


@pytest.mark.asyncio
class TestApprovalIsolation:
    async def test_parent_grant_does_not_approve_subagent(
        self, tools: dict[str, FunctionTool], executed: list[str]
    ) -> None:
        alice = Human(deploy="always")
        bob = Human(deploy="n")
        sub = Agent("sub", config=TestConfig(ToolCallEvent("deploy"), "done"), tools=[tools["deploy"]], hitl_hook=bob)
        parent = Agent(
            "parent",
            config=TestConfig(ToolCallEvent("deploy"), delegate(), "done"),
            tools=[tools["deploy"], sub.as_tool(description="sub")],
            hitl_hook=alice,
        )

        await parent.ask("Go")

        assert alice.asked == ["deploy"]
        assert bob.asked == ["deploy"]
        assert executed == ["deploy"]

    async def test_subagent_grant_does_not_approve_parent(
        self, tools: dict[str, FunctionTool], executed: list[str]
    ) -> None:
        alice = Human(read_logs="always", purge_cache="n")
        bob = Human(purge_cache="always")
        sub = Agent(
            "sub", config=TestConfig(ToolCallEvent("purge_cache"), "done"), tools=[tools["purge_cache"]], hitl_hook=bob
        )
        parent = Agent(
            "parent",
            config=TestConfig(ToolCallEvent("read_logs"), delegate(), ToolCallEvent("purge_cache"), "done"),
            tools=[tools["read_logs"], tools["purge_cache"], sub.as_tool(description="sub")],
            hitl_hook=alice,
        )

        await parent.ask("Go")

        assert bob.asked == ["purge_cache"]
        assert alice.asked == ["read_logs", "purge_cache"]
        assert executed == ["read_logs", "purge_cache"]

    @pytest.mark.parametrize("next_turn", [False, True], ids=["sibling", "parent-next-turn"])
    async def test_subagent_grant_does_not_survive_the_delegation(
        self, tools: dict[str, FunctionTool], executed: list[str], next_turn: bool
    ) -> None:
        human = Human(read_logs="always", purge_cache="always")
        sub = Agent("sub", config=TestConfig(ToolCallEvent("purge_cache"), "done"), tools=[tools["purge_cache"]])
        parent = Agent(
            "parent",
            config=TestConfig(
                ToolCallEvent("read_logs"), delegate(), "done", ToolCallEvent("purge_cache"), "done again"
            )
            if next_turn
            else TestConfig(ToolCallEvent("read_logs"), delegate(), delegate(), "done"),
            tools=[tools["read_logs"], tools["purge_cache"], sub.as_tool(description="sub")],
            hitl_hook=human,
        )

        reply = await parent.ask("Go")
        if next_turn:
            await reply.ask("Again")

        assert human.asked == ["read_logs", "purge_cache", "purge_cache"]
        assert executed == ["read_logs", "purge_cache", "purge_cache"]

    async def test_subagent_can_reuse_its_own_grant_without_a_parent_grant(
        self, tools: dict[str, FunctionTool], executed: list[str]
    ) -> None:
        human = Human(purge_cache="always")
        sub = Agent(
            "sub",
            config=TestConfig(ToolCallEvent("purge_cache"), ToolCallEvent("purge_cache"), "done"),
            tools=[tools["purge_cache"]],
        )
        parent = Agent(
            "parent",
            config=TestConfig(delegate(), ToolCallEvent("purge_cache"), "done"),
            tools=[tools["purge_cache"], sub.as_tool(description="sub")],
            hitl_hook=human,
        )

        await parent.ask("Go")

        assert human.asked == ["purge_cache", "purge_cache"]
        assert executed == ["purge_cache", "purge_cache", "purge_cache"]
