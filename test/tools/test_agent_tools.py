# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from dataclasses import asdict

import pytest
from dirty_equals import IsPartialDict

from ag2 import Agent, ToolResult, tool
from ag2.events import ToolCallEvent, ToolResultEvent, ToolResultsEvent
from ag2.testing import Gate, TestConfig, TrackingConfig
from ag2.tools.types import FunctionToolSchema


@pytest.mark.asyncio
class TestAgentToolRegistration:
    @pytest.mark.parametrize("registration", ["function", "tool", "agent.tool"])
    async def test_registered_function_is_offered_and_callable(self, registration: str) -> None:
        def my_tool(a: str, b: int) -> str:
            """Tool description."""
            return a * b

        call = ToolCallEvent("my_tool", arguments='{"a":"abc","b":2}')
        config = TrackingConfig(TestConfig(call, "Done"))
        if registration == "agent.tool":
            agent = Agent("test", config=config)
            agent.tool(my_tool)
        else:
            agent = Agent("test", config=config, tools=[tool(my_tool) if registration == "tool" else my_tool])

        await agent.ask("Repeat abc twice")

        request, follow_up = config.calls
        [schema] = request.tools
        assert isinstance(schema, FunctionToolSchema)
        assert schema.function.name == "my_tool"
        assert schema.function.description == "Tool description."
        assert schema.function.parameters == IsPartialDict({"required": ["a", "b"]})
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "abcabc")])

    async def test_agent_tool_decorator_options_override(self) -> None:
        config = TrackingConfig(TestConfig("Done"))
        agent = Agent("test", config=config)

        @agent.tool(name="another_name", description="another_description")
        def my_tool(a: str, b: int) -> str:
            """Tool description."""
            return a * b

        await agent.ask("What can you do?")

        [request] = config.calls
        [schema] = request.tools
        assert asdict(schema) == {
            "function": IsPartialDict({"description": "another_description", "name": "another_name"}),
            "type": "function",
            "defer_loading": False,
        }


@pytest.mark.asyncio
async def test_final_tool_skips_second_model_call() -> None:
    def my_tool() -> ToolResult:
        return ToolResult({"data": "result"}, final=True)

    config = TrackingConfig(TestConfig(ToolCallEvent("my_tool"), "Unexpected model reply"))
    agent = Agent("test", tools=[my_tool], config=config)

    result = await agent.ask("Hi!")

    assert result.body is not None
    assert json.loads(result.body) == {"data": "result"}
    assert len(config.calls) == 1


@pytest.mark.asyncio
async def test_concurrent_tool_execution() -> None:
    """All three tools must be running before any of them can finish."""
    gate = Gate()
    finished: list[str] = []

    async def run(name: str) -> str:
        await gate.pause()
        finished.append(name)
        return f"result_{name}"

    async def slow_tool_a() -> str:
        return await run("a")

    async def slow_tool_b() -> str:
        return await run("b")

    async def slow_tool_c() -> str:
        return await run("c")

    agent = Agent(
        "test_agent",
        tools=[slow_tool_a, slow_tool_b, slow_tool_c],
        config=TestConfig(
            [ToolCallEvent("slow_tool_a"), ToolCallEvent("slow_tool_b"), ToolCallEvent("slow_tool_c")],
            "result",
        ),
    )

    task = asyncio.create_task(agent.ask("Execute all tools"))
    try:
        await gate.wait_until_running(3, timeout=2.0)
    finally:
        gate.release()
        result = await task
    assert result.body == "result"
    assert gate.peak == 3
    assert sorted(finished) == ["a", "b", "c"]
