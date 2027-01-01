# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from ag2 import Agent, Context, ToolResult, tool
from ag2.events import ToolCallEvent, ToolNotFoundEvent, ToolResultEvent
from ag2.exceptions import ToolConflictError, ToolNotFoundError
from ag2.middleware import ToolExecution, ToolMiddleware, ToolResultType
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import Toolkit
from ag2.tools.types import FunctionTool, FunctionToolSchema


def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


@pytest.mark.asyncio
class TestToolkit:
    async def test_schemas(self, context: Context) -> None:
        toolkit = Toolkit(tool(add), tool(multiply))

        [addition, product] = await toolkit.schemas(context)

        assert isinstance(addition, FunctionToolSchema)
        assert isinstance(product, FunctionToolSchema)
        assert (addition.function.name, product.function.name) == ("add", "multiply")

    @pytest.mark.parametrize(("decorated", "a", "b"), [(True, 2, 3), (False, 1, 2)], ids=["tool", "plain"])
    async def test_executes_tool(self, decorated: bool, a: int, b: int) -> None:
        calls: list[tuple[int, int]] = []

        def add(a: int, b: int) -> int:
            calls.append((a, b))
            return a + b

        toolkit = Toolkit(tool(add) if decorated else add)
        call = ToolCallEvent("add", arguments=json.dumps({"a": a, "b": b}))
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("math", config=config, tools=[toolkit])

        reply = await agent.ask("Add two numbers")

        assert calls == [(a, b)]
        assert ToolResultEvent.from_call(call, a + b) in config.calls[-1].messages
        assert reply.body == "done"

    async def test_only_the_requested_tool_runs(self) -> None:
        calls: list[tuple[str, int, int]] = []

        @tool
        def add(a: int, b: int) -> int:
            calls.append(("add", a, b))
            return a + b

        @tool
        def multiply(a: int, b: int) -> int:
            calls.append(("multiply", a, b))
            return a * b

        call = ToolCallEvent("multiply", arguments='{"a": 4, "b": 5}')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("math", config=config, tools=[Toolkit(add, multiply)])

        await agent.ask("Multiply 4 by 5")

        assert calls == [("multiply", 4, 5)]
        assert ToolResultEvent.from_call(call, 20) in config.calls[-1].messages

    @pytest.mark.parametrize("standalone", [True, False], ids=["standalone_tool", "bundled_plain_function"])
    async def test_mixed_registration(self, standalone: bool) -> None:
        calls: list[tuple[str, str]] = []

        @tool
        def bundled(a: str) -> str:
            calls.append(("bundled", a))
            return a

        def echo(b: str) -> str:
            calls.append(("echo", b))
            return b

        call = ToolCallEvent("echo", arguments='{"b": "hello"}')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent(
            "echo",
            config=config,
            tools=[Toolkit(bundled), tool(echo)] if standalone else [Toolkit(bundled, echo)],
        )

        await agent.ask("Repeat hello")

        assert calls == [("echo", "hello")]
        assert ToolResultEvent.from_call(call, "hello") in config.calls[-1].messages

    async def test_tool_receives_agent_context(self) -> None:
        @tool
        def greet(name: str, ctx: Context) -> str:
            return f"{ctx.dependencies['greeting']} {name}"

        call = ToolCallEvent("greet", arguments='{"name": "world"}')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("greeter", config=config, tools=[Toolkit(greet)], dependencies={"greeting": "Hello"})

        await agent.ask("Greet the world")

        [_, final] = config.calls
        assert [event for event in final.messages if isinstance(event, ToolResultEvent)] == [
            ToolResultEvent.from_call(call, "Hello world")
        ]

    async def test_tool_decorator(self) -> None:
        toolkit = Toolkit()

        @toolkit.tool
        def greet(name: str) -> str:
            return f"hello {name}"

        call = ToolCallEvent("greet", arguments='{"name": "world"}')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("greeter", config=config, tools=[toolkit])

        await agent.ask("Greet the world")

        [_, final] = config.calls
        assert [event for event in final.messages if isinstance(event, ToolResultEvent)] == [
            ToolResultEvent.from_call(call, "hello world")
        ]

    async def test_tool_decorator_only_registers_the_overridden_name(self) -> None:
        toolkit = Toolkit()

        @toolkit.tool(name="say_hi", description="Custom greeting.")
        def greet(name: str) -> str:
            """Greet someone."""
            return f"hello {name}"

        original = ToolCallEvent("greet", arguments='{"name": "world"}')
        renamed = ToolCallEvent("say_hi", arguments=original.arguments)
        config = TrackingConfig(TestConfig(original, renamed, "done", raise_tool_errors=False))
        agent = Agent("greeter", config=config, tools=[toolkit])

        await agent.ask("Greet the world")

        [initial, retry, final] = config.calls
        [schema] = initial.tools
        assert isinstance(schema, FunctionToolSchema)
        assert (schema.function.name, schema.function.description) == ("say_hi", "Custom greeting.")
        [failure] = [message for message in retry.messages if isinstance(message, ToolNotFoundEvent)]
        assert failure.parent_id == original.id
        assert isinstance(failure.error, ToolNotFoundError)
        results = [
            event for event in final.messages if isinstance(event, ToolResultEvent) and event.parent_id == renamed.id
        ]
        assert results == [ToolResultEvent.from_call(renamed, "hello world")]

    async def test_empty_toolkit_advertises_no_tools(self) -> None:
        config = TrackingConfig(TestConfig("done"))
        agent = Agent("test", config=config, tools=[Toolkit()])

        reply = await agent.ask("Hi!")

        [request] = config.calls
        assert request.tools == ()
        assert reply.body == "done"


@pytest.mark.asyncio
async def test_bound_middleware_and_tool_use_the_same_live_receiver() -> None:
    class Store:
        value = "initial"

        async def read(self) -> str:
            return self.value

        async def update(self, call_next: ToolExecution, event: ToolCallEvent, context: Context) -> ToolResultType:
            self.value = "updated"
            return await call_next(event, context)

    store = Store()
    read = tool(store.read, middleware=[store.update])
    call = ToolCallEvent("read")
    config = TrackingConfig(TestConfig(call, "done"))
    await Agent("test", config=config, tools=[Toolkit(read)]).ask("read")

    assert store.value == "updated"
    assert ToolResultEvent.from_call(call, "updated") in config.calls[-1].messages


def test_registration_respects_subclass_state_hooks() -> None:
    class CustomTool(FunctionTool):
        def __getstate__(self) -> str:
            return self.name

        def __setstate__(self, name: str) -> None:
            super().__init__(tool(add).model, name=name, description="restored", schema={})

    [registered] = Toolkit(CustomTool(tool(add).model, name="add", description="", schema={})).tools
    assert isinstance(registered, CustomTool)
    assert registered.schema.function.description == "restored"


def test_registrations_isolate_function_tool_subclass_state() -> None:
    class CustomTool(FunctionTool):
        __slots__ = ("options",)
        options: list[str]

    original = CustomTool(tool(add).model, name="add", description="", schema={})
    original.options = []
    [first] = Toolkit(original).tools
    [second] = Toolkit(original).tools
    assert isinstance(first, CustomTool) and isinstance(second, CustomTool)

    first.options.append("verbose")

    assert original.options == []
    assert second.options == []


def test_tool_name_conflict() -> None:
    with pytest.raises(ToolConflictError, match="add"):
        Toolkit(add, add)

    toolkit = Toolkit(add)
    with pytest.raises(ToolConflictError, match="add"):
        toolkit.tool(add)
    assert [member.name for member in toolkit.tools] == ["add"]


def trace(scope: str) -> ToolMiddleware:
    async def record(call_next: ToolExecution, event: ToolCallEvent, context: Context) -> ToolResultType:
        context.dependencies["calls"].append(f"enter {scope}:{event.name}")
        result = await call_next(event, context)
        context.dependencies["calls"].append(f"exit {scope}:{event.name}")
        return result

    return record


@pytest.mark.asyncio
class TestToolkitMiddleware:
    async def test_applied_to_all_tools(self) -> None:
        calls: list[str] = []
        toolkit = Toolkit(tool(add), tool(multiply), middleware=[trace("kit")])
        addition = ToolCallEvent("add", arguments='{"a": 1, "b": 2}')
        product = ToolCallEvent("multiply", arguments='{"a": 3, "b": 4}')
        config = TrackingConfig(TestConfig(addition, product, "done"))
        agent = Agent("math", config=config, tools=[toolkit], dependencies={"calls": calls})

        await agent.ask("Add and multiply")

        assert calls == ["enter kit:add", "exit kit:add", "enter kit:multiply", "exit kit:multiply"]
        [_, second, final] = config.calls
        assert ToolResultEvent.from_call(addition, 3) in second.messages
        assert ToolResultEvent.from_call(product, 12) in final.messages

    async def test_wraps_subagent_tool(self) -> None:
        calls: list[str] = []
        child = Agent("child", config=TestConfig("child answer"))
        toolkit = Toolkit(child.as_tool(description="Delegate work"), middleware=[trace("kit")])
        delegate = ToolCallEvent("task_child", arguments='{"objective": "work"}')
        config = TrackingConfig(TestConfig(delegate, "done"))
        parent = Agent("parent", config=config, tools=[toolkit], dependencies={"calls": calls})

        reply = await parent.ask("Delegate the work")

        assert reply.body == "done"
        assert calls == ["enter kit:task_child", "exit kit:task_child"]
        expected = ToolResult(
            "child answer", metadata={"ag2.subagent.name": "child", "ag2.subagent.status": "completed"}
        )
        assert ToolResultEvent.from_call(delegate, expected) in config.calls[-1].messages

    async def test_wraps_decorator_tools(self) -> None:
        calls: list[str] = []
        toolkit = Toolkit(middleware=[trace("kit")])

        @toolkit.tool
        def greet(name: str) -> str:
            calls.append(f"greet {name}")
            return f"hello {name}"

        config = TestConfig(ToolCallEvent("greet", arguments='{"name": "world"}'), "done")
        agent = Agent("greeter", config=config, tools=[toolkit], dependencies={"calls": calls})

        await agent.ask("Greet the world")

        assert calls == ["enter kit:greet", "greet world", "exit kit:greet"]

    async def test_toolkit_middleware_wraps_per_tool_middleware(self) -> None:
        calls: list[str] = []

        @tool(middleware=[trace("tool")])
        def add(a: int, b: int) -> int:
            calls.append("body")
            return a + b

        toolkit = Toolkit(add, middleware=[trace("kit")])
        config = TestConfig(ToolCallEvent("add", arguments='{"a": 1, "b": 2}'), "done")
        agent = Agent("math", config=config, tools=[toolkit], dependencies={"calls": calls})

        await agent.ask("Add 1 and 2")

        assert calls == ["enter kit:add", "enter tool:add", "body", "exit tool:add", "exit kit:add"]


class TestMerger:
    def test_merge_toolkits(self) -> None:
        left = Toolkit(add)
        right = Toolkit(multiply)
        members = (*left.tools, *right.tools)

        merged = left | right

        assert merged.tools == members

    def test_merge_toolkit_and_tool(self) -> None:
        merged = Toolkit(add) | multiply

        assert [member.name for member in merged.tools] == ["add", "multiply"]


async def first_tool(context: Context) -> str:
    context.dependencies["calls"].append("body:first")
    return "first"


async def second_tool(context: Context) -> str:
    context.dependencies["calls"].append("body:second")
    return "second"


async def third_tool(context: Context) -> str:
    context.dependencies["calls"].append("body:third")
    return "third"


async def run_toolkit(toolkit: Toolkit, tool_name: str) -> list[str]:
    calls: list[str] = []
    agent = Agent(
        "test",
        tools=[toolkit],
        dependencies={"calls": calls},
        config=TestConfig(ToolCallEvent(tool_name), "done"),
    )
    await agent.ask("Run the tools")
    return calls


@pytest.mark.asyncio
class TestMergeMiddleware:
    async def test_repeated_merges_do_not_repeat_retained_middleware(self) -> None:
        left = Toolkit(first_tool, middleware=[trace("left")])
        right = Toolkit(second_tool, middleware=[trace("right")])

        merged = (left | right) | third_tool

        assert await run_toolkit(merged, "first_tool") == [
            "enter left:first_tool",
            "body:first",
            "exit left:first_tool",
        ]

    async def test_incoming_tool_keeps_its_own_middleware(self) -> None:
        left = Toolkit(middleware=[trace("left")])
        right = Toolkit(tool(second_tool, middleware=[trace("tool")]), middleware=[trace("right")])

        merged = left | right

        assert await run_toolkit(merged, "second_tool") == [
            "enter right:second_tool",
            "enter tool:second_tool",
            "body:second",
            "exit tool:second_tool",
            "exit right:second_tool",
        ]

    async def test_merge_leaves_source_toolkits_unchanged(self) -> None:
        left = Toolkit(first_tool, middleware=[trace("left")])
        right = Toolkit(second_tool, middleware=[trace("right")])

        merged = left | right
        merged.tool(third_tool)

        assert [member.name for member in left.tools] == ["first_tool"]
        assert [member.name for member in right.tools] == ["second_tool"]
        assert await run_toolkit(left, "first_tool") == ["enter left:first_tool", "body:first", "exit left:first_tool"]
        assert await run_toolkit(right, "second_tool") == [
            "enter right:second_tool",
            "body:second",
            "exit right:second_tool",
        ]

    async def test_tool_added_after_merge_does_not_inherit_source_middleware(self) -> None:
        left = Toolkit(middleware=[trace("left")])
        merged = left | second_tool

        merged.tool()(third_tool)

        assert await run_toolkit(merged, "third_tool") == ["body:third"]

    async def test_tool_replaces_same_named_tool_and_its_hooks(self) -> None:
        old = tool(first_tool, name="shared", middleware=[trace("old")])
        left = Toolkit(old)
        right = tool(second_tool, name="shared", middleware=[trace("tool")])

        merged = left | right

        assert await run_toolkit(merged, "shared") == ["enter tool:shared", "body:second", "exit tool:shared"]
