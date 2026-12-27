# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from typing import Annotated

import pytest

from ag2 import Agent, Context, Inject, events, tool
from ag2.exceptions import HumanInputNotProvidedError
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.executor import nested_dispatch


@tool
async def slow(started: Annotated[asyncio.Event, Inject()], stopped: Annotated[asyncio.Event, Inject()]) -> None:
    started.set()
    try:
        await asyncio.Event().wait()
    finally:
        await asyncio.sleep(0)  # Joining must include asynchronous cleanup.
        stopped.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("hitl", [False, True])
async def test_terminal_operation_stops_parallel_sibling(hitl: bool) -> None:
    started, stopped = asyncio.Event(), asyncio.Event()
    continued: list[str] = []

    @tool
    async def stop() -> events.ToolResult:
        await started.wait()
        if hitl:
            raise HumanInputNotProvidedError("no approval channel")
        return events.ToolResult("finished", final=True)

    @tool
    async def report(context: Context) -> str:
        async with nested_dispatch(context, allowed=[slow, stop]) as dispatch:
            await asyncio.gather(dispatch("slow", {}), dispatch("stop", {}))
            continued.append("after terminal")
        return "unexpected"

    model = TrackingConfig(TestConfig(events.ToolCallEvent("report"), "unexpected"))
    agent = Agent("assistant", config=model, tools=[report, slow, stop])
    dependencies = {"started": started, "stopped": stopped}
    async with asyncio.timeout(5):
        if hitl:
            with pytest.raises(HumanInputNotProvidedError, match="no approval channel"):
                await agent.ask("run", dependencies=dependencies)
        else:
            reply = await agent.ask("run", dependencies=dependencies)
            assert reply.body == "finished"
    assert not continued
    assert stopped.is_set()
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_nested_call_reaches_live_observers_before_outer_timeout() -> None:
    seen: list[events.ToolCallEvent] = []
    started = asyncio.Event()

    async def observe(event: events.ToolCallEvent) -> None:
        seen.append(event)

    @tool
    async def lookup() -> None:
        started.set()
        await asyncio.Event().wait()

    @tool(timeout=0.1)
    async def report(context: Context) -> None:
        async with nested_dispatch(context, allowed=[lookup]) as dispatch:
            await dispatch("lookup", {})

    outer = events.ToolCallEvent("report")
    model = TestConfig(outer, "done", raise_tool_errors=False)
    async with Agent("test", config=model, tools=[report, lookup]).run("run") as run:
        run.stream.where(events.ToolCallEvent.name == "lookup").subscribe(observe)
        await run.result()
    assert started.is_set()
    (child,) = seen
    assert child.outer_call_id == outer.id
    (error,) = await run.stream.history.where(events.ToolErrorEvent).all()
    assert error.parent_id == outer.id and isinstance(error.error, TimeoutError)


@pytest.mark.asyncio
async def test_timeout_does_not_turn_private_cleanup_failure_into_model_input() -> None:
    @tool
    async def block() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            raise ValueError("private cleanup details")

    @tool(timeout=0.1)
    async def report(context: Context) -> None:
        async with nested_dispatch(context, allowed=[block]) as dispatch:
            await dispatch("block", {})

    outer = events.ToolCallEvent("report")
    model = TrackingConfig(TestConfig(outer, "done", raise_tool_errors=False))
    reply = await Agent("assistant", config=model, tools=[report, block]).ask("run")
    child, error = await reply.context.stream.history.where(events.ToolErrorEvent).all()
    assert child.outer_call_id == outer.id
    assert error.parent_id == outer.id and isinstance(error.error, TimeoutError)
    assert "private cleanup details" not in str([e.to_dict() for e in model.calls[-1].messages])


@pytest.mark.asyncio
async def test_scope_exit_joins_background_operation() -> None:
    started, stopped = asyncio.Event(), asyncio.Event()
    pending: list[asyncio.Task[events.ToolResultEvent]] = []

    @tool
    async def report(context: Context) -> str:
        async with nested_dispatch(context, allowed=[slow]) as dispatch:
            pending.append(asyncio.create_task(dispatch("slow", {})))
            await started.wait()
        assert stopped.is_set()
        await asyncio.wait(pending)
        return "finished"

    agent = Agent("assistant", config=TestConfig(events.ToolCallEvent("report"), "done"), tools=[report, slow])
    async with asyncio.timeout(5):
        reply = await agent.ask("run", dependencies={"started": started, "stopped": stopped})
    (result,) = await reply.context.stream.history.where(events.ToolResultEvent).all()
    assert result.result == events.ToolResult("finished")
    assert pending[0].cancelled()
    assert stopped.is_set()


@pytest.mark.asyncio
async def test_parallel_nested_calls_complete_independently() -> None:
    rendezvous = asyncio.Barrier(2)

    @tool
    async def lookup(key: str) -> str:
        await rendezvous.wait()
        return key

    @tool
    async def report(context: Context) -> str:
        async with nested_dispatch(context, allowed=[lookup]) as dispatch:
            results = await asyncio.gather(dispatch("lookup", {"key": "a"}), dispatch("lookup", {"key": "b"}))
        assert [event.result for event in results] == [events.ToolResult("a"), events.ToolResult("b")]
        return "both"

    outer = events.ToolCallEvent("report")
    model = TrackingConfig(TestConfig(outer, "done"))
    async with asyncio.timeout(5):
        await Agent("assistant", config=model, tools=[report, lookup]).ask("run")
    assert model.calls[-1].messages[-1] == events.ToolResultsEvent([events.ToolResultEvent.from_call(outer, "both")])
