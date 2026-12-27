# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent, Context, Toolkit, tool
from ag2.events import ToolCallEvent, ToolResultEvent, ToolResultsEvent
from ag2.middleware import approval_required
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import AnthropicBashTool


@pytest.mark.asyncio
class TestToolsDeclaredInCode:
    async def test_later_tool_overrides_an_earlier_one_with_a_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        def deploy() -> str:
            pytest.fail("overridden toolkit function must not run")

        @tool(name="deploy")
        def my_deploy() -> str:
            return "deployed"

        call = ToolCallEvent(name="deploy")
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("test", tools=[Toolkit(deploy), my_deploy], config=config)

        with caplog.at_level("WARNING"):
            await agent.ask("Deploy")

        [warning] = caplog.records
        assert "deploy" in warning.getMessage()
        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "deployed")])

    async def test_the_same_tool_passed_twice_runs_once(self) -> None:
        runs: list[str] = []

        @tool
        def deploy() -> str:
            runs.append("deploy")
            return "deployed"

        config = TrackingConfig(TestConfig(ToolCallEvent(name="deploy"), "done"))
        await Agent("test", tools=[deploy, deploy], config=config).ask("Deploy")

        first, _ = config.calls
        assert len(first.tools) == 1
        assert runs == ["deploy"]

    async def test_denial_is_not_bypassed_by_an_earlier_ungated_tool(self) -> None:
        @tool(name="deploy")
        def ungated() -> str:
            pytest.fail("overridden tool must not run")

        @tool(name="deploy", middleware=[approval_required(denied_message="Deploy denied")])
        def gated() -> str:
            pytest.fail("denied tool must not run")

        call = ToolCallEvent(name="deploy")
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("test", tools=[ungated, gated], config=config)

        await agent.ask("Deploy", hitl_hook=lambda _: "n")

        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "Deploy denied")])

    @pytest.mark.parametrize("builtin_first", [True, False], ids=["builtin-first", "function-first"])
    async def test_function_and_builtin_sharing_a_name_resolve_by_order(
        self, builtin_first: bool, context: Context
    ) -> None:
        @tool
        def bash(command: str) -> str:
            return command

        builtin = AnthropicBashTool()
        tools = [builtin, bash] if builtin_first else [bash, builtin]
        config = TrackingConfig(TestConfig("done"))

        await Agent("test", tools=tools, config=config).ask("Run it")

        [request] = config.calls
        assert request.tools == tuple(await tools[-1].schemas(context))
