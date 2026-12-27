# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent, Context, ToolResult, tool
from ag2.events import BaseEvent, TextInput, ToolCallEvent, ToolErrorEvent, ToolResultEvent, ToolResultsEvent
from ag2.middleware import BaseMiddleware, Middleware, ToolExecution, ToolMiddleware, ToolResultType
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import Toolkit


class RecordExecution(BaseMiddleware):
    def __init__(self, event: BaseEvent, context: Context, log: list[str], tag: str) -> None:
        super().__init__(event, context)
        self.log = log
        self.tag = tag

    async def on_tool_execution(
        self, call_next: ToolExecution, event: ToolCallEvent, context: Context
    ) -> ToolResultType:
        self.log.append(f"{self.tag}: {event.name}")
        result = await call_next(event, context)
        assert result == ToolResultEvent.from_call(event, "ok")
        self.log.append(f"{self.tag}: done")
        return result


class RecoverError(BaseMiddleware):
    async def on_tool_execution(
        self, call_next: ToolExecution, event: ToolCallEvent, context: Context
    ) -> ToolResultType:
        result = await call_next(event, context)
        assert isinstance(result, ToolErrorEvent)
        assert isinstance(result.error, ValueError)
        return ToolResultEvent.from_call(event, f"Recovered: {result.error}")


class Increment(BaseMiddleware):
    async def on_tool_execution(
        self, call_next: ToolExecution, event: ToolCallEvent, context: Context
    ) -> ToolResultType:
        event.serialized_arguments["x"] += 1
        result = await call_next(event, context)
        assert isinstance(result, ToolResultEvent)
        [part] = result.result.parts
        assert isinstance(part, TextInput)
        part.content += "!"
        return result


@pytest.mark.asyncio
class TestToolExecutionMiddleware:
    @pytest.mark.parametrize("local_hooks", [False, True])
    async def test_agent_hooks_wrap_tool_hooks(self, local_hooks: bool) -> None:
        log: list[str] = []

        def record(tag: str) -> ToolMiddleware:
            async def hook(call_next: ToolExecution, event: ToolCallEvent, context: Context) -> ToolResultType:
                log.append(f"{tag}: {event.name}")
                result = await call_next(event, context)
                log.append(f"{tag}: done")
                return result

            return hook

        @tool(middleware=[record("b"), record("c")] if local_hooks else [])
        def run() -> str:
            log.append("executed")
            return "ok"

        agent = Agent(
            "test",
            config=TestConfig(ToolCallEvent("run"), "done"),
            tools=[run],
            middleware=[Middleware(RecordExecution, tag=tag, log=log) for tag in ("a" if local_hooks else "abc")],
        )
        await agent.ask("Go")

        assert log == ["a: run", "b: run", "c: run", "executed", "c: done", "b: done", "a: done"]

    async def test_replaces_a_tool_error_before_it_reaches_the_model(self) -> None:
        def fail() -> str:
            raise ValueError("tool execution error")

        call = ToolCallEvent("fail")
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("test", config=config, tools=[fail], middleware=[RecoverError])
        await agent.ask("Go")

        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([
            ToolResultEvent.from_call(call, "Recovered: tool execution error")
        ])

    async def test_mutates_arguments_and_result(self) -> None:
        received: list[int] = []

        @tool
        def echo(x: int) -> str:
            received.append(x)
            return str(x)

        call = ToolCallEvent("echo", arguments='{"x": 1}')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("test", config=config, tools=[echo], middleware=[Increment] * 3)
        await agent.ask("Go")

        assert received == [4]
        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "4!!!")])

    @pytest.mark.parametrize("use_toolkit", [False, True])
    async def test_tool_decorator_registers_middleware(self, use_toolkit: bool) -> None:
        calls: list[str] = []

        async def hook(call_next: ToolExecution, event: ToolCallEvent, context: Context) -> ToolResultType:
            calls.append(event.name)
            return await call_next(event, context)

        config = TestConfig(ToolCallEvent("run"), "done")
        target = Toolkit() if use_toolkit else Agent("test", config=config)

        @target.tool(middleware=[hook])
        def run() -> str:
            return "ok"

        agent = Agent("test", config=config, tools=[target]) if isinstance(target, Toolkit) else target
        await agent.ask("Go")
        assert calls == ["run"]


class CountingMiddleware:
    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self, call_next: ToolExecution, event: ToolCallEvent, context: Context) -> ToolResultType:
        self.calls += 1
        result = await call_next(event, context)
        assert isinstance(result, ToolResultEvent)
        result.result.parts.append(TextInput(f"call {self.calls}"))
        return result


class SharedCounter:
    def __init__(self) -> None:
        self.calls = 0


class BudgetMiddleware:
    async def __call__(self, call_next: ToolExecution, event: ToolCallEvent, context: Context) -> ToolResultType:
        context.dependencies[SharedCounter].calls += 1
        return await call_next(event, context)


def first() -> str:
    return "a"


def second() -> str:
    return "b"


@pytest.fixture
def tool_calls() -> tuple[ToolCallEvent, ToolCallEvent]:
    return ToolCallEvent("first"), ToolCallEvent("second")


@pytest.fixture
def config(tool_calls: tuple[ToolCallEvent, ToolCallEvent]) -> TrackingConfig:
    return TrackingConfig(TestConfig(*tool_calls, "done"))


@pytest.mark.asyncio
class TestSharedToolMiddleware:
    @pytest.mark.parametrize("toolkit", [False, True])
    async def test_class_hook_is_copied_per_tool(
        self, config: TrackingConfig, tool_calls: tuple[ToolCallEvent, ToolCallEvent], toolkit: bool
    ) -> None:
        shared = CountingMiddleware()
        tools = [tool(first, middleware=[shared]), tool(second, middleware=[shared])]
        agent = Agent("test", config=config, tools=[Toolkit(*tools)] if toolkit else tools)
        await agent.ask("Go")

        assert shared.calls == 0
        for follow_up, call, value in zip(config.calls[1:], tool_calls, ("a", "b"), strict=True):
            expected = ToolResultEvent.from_call(call, ToolResult(value, "call 1"))
            assert follow_up.messages[-1] == ToolResultsEvent([expected])

    async def test_function_hook_stays_shared(self, config: TrackingConfig) -> None:
        calls: list[str] = []

        async def hook(call_next: ToolExecution, event: ToolCallEvent, context: Context) -> ToolResultType:
            calls.append(event.name)
            return await call_next(event, context)

        tools = [tool(first, middleware=[hook]), tool(second, middleware=[hook])]
        await Agent("test", config=config, tools=tools).ask("Go")
        assert calls == ["first", "second"]

    async def test_dependency_is_shared_across_tools_and_asks(self, config: TrackingConfig) -> None:
        counter = SharedCounter()
        hook = BudgetMiddleware()
        tools = [tool(first, middleware=[hook]), tool(second, middleware=[hook])]
        agent = Agent("test", config=config, tools=tools, dependencies={SharedCounter: counter})

        await agent.ask("Go")
        assert counter.calls == 2
        await agent.ask("Again")
        assert counter.calls == 4
