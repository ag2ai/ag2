# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import sys
import threading
from collections.abc import AsyncGenerator, Generator
from typing import Annotated

import pytest
from fast_depends import Depends
from freezegun import freeze_time
from freezegun.api import FrozenDateTimeFactory

from ag2 import Agent, Context, MemoryStream, Plugin, Toolkit, tool
from ag2.events import ToolCallEvent, ToolErrorEvent, ToolResultEvent, ToolResultsEvent
from ag2.middleware import ToolExecution, ToolResultType
from ag2.testing import Gate, TestConfig, TrackingConfig


@pytest.fixture
def clock() -> Generator[FrozenDateTimeFactory]:
    # Don't force lazy SDK exports to load under freezegun's replacement datetime.
    lazy_modules = [
        name
        for name, module in list(sys.modules.items())
        if module is not None
        and not name.startswith("asyncio")
        and ("__getattr__" in vars(module) or hasattr(type(module), "__getattr__"))
    ]
    # Keep pytest's duration measurements on the real clock across fixture setup and teardown.
    with freeze_time(ignore=["_pytest.timing", *lazy_modules]) as frozen:
        assert isinstance(frozen, FrozenDateTimeFactory)
        yield frozen


@pytest.mark.asyncio
async def test_timeout_returns_error_and_parallel_sibling_result(clock: FrozenDateTimeFactory) -> None:
    call = ToolCallEvent(name="work")
    sibling = ToolCallEvent(name="sibling")
    config = TrackingConfig(TestConfig([call, sibling], "done", raise_tool_errors=False))
    gate = Gate()
    cleanup: list[str] = []
    agent = Agent("test", config=config)

    async def resource() -> AsyncGenerator[str]:
        try:
            yield "resource"
        finally:
            await asyncio.sleep(0)
            cleanup.append("dependency")

    @agent.tool(timeout=30)
    async def work(value: Annotated[str, Depends(resource)]) -> str:
        try:
            await gate.pause()
            return value
        finally:
            cleanup.append("tool")

    @agent.tool(name="sibling")
    def immediate() -> str:
        return "ok"

    task = asyncio.create_task(agent.ask("Run both tools"))
    await gate.wait_until_running()
    clock.tick(31)
    reply = await task

    assert reply.body == "done"
    assert gate.cancelled
    assert cleanup == ["tool", "dependency"]
    _, follow_up = config.calls
    assert follow_up.messages[-1] == ToolResultsEvent([
        ToolErrorEvent.from_call(call, TimeoutError("Tool 'work' timed out after 30 seconds")),
        ToolResultEvent.from_call(sibling, "ok"),
    ])


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_timeout(timeout: float) -> None:
    def work() -> str:
        return "ok"

    with pytest.raises(ValueError, match="`timeout` must be a finite number > 0 seconds or None"):
        tool(work, timeout=timeout)


@pytest.mark.asyncio
@pytest.mark.parametrize("registration", ["toolkit", "plugin", "agent"])
async def test_timeout_applies_through_every_registration_helper(
    registration: str, clock: FrozenDateTimeFactory
) -> None:
    gate = Gate()
    config = TestConfig(ToolCallEvent(name="work"), "done")

    async def wait_for_release() -> str:
        await gate.pause()
        return "released"

    if registration == "toolkit":
        toolkit = Toolkit()
        toolkit.tool(name="work", timeout=30)(wait_for_release)
        agent = Agent("test", config=config, tools=[toolkit])
    elif registration == "plugin":
        plugin = Plugin()
        plugin.tool(name="work", timeout=30)(wait_for_release)
        agent = Agent("test", config=config, plugins=[plugin])
    else:
        agent = Agent("test", config=config)
        agent.tool(name="work", timeout=30)(wait_for_release)

    task = asyncio.create_task(agent.ask("Run work"))
    await gate.wait_until_running()
    clock.tick(31)
    with pytest.raises(TimeoutError, match="^Tool 'work' timed out after 30 seconds$"):
        await task
    assert gate.cancelled


@pytest.mark.asyncio
async def test_sync_timeout_stops_waiting_but_thread_finishes_later(clock: FrozenDateTimeFactory) -> None:
    started = threading.Event()
    release = threading.Event()
    settled = threading.Event()

    @tool(timeout=30)
    def work() -> str:
        started.set()
        try:
            release.wait(timeout=5)
            return "late result"
        finally:
            settled.set()

    call = ToolCallEvent(name="work")
    config = TrackingConfig(TestConfig(call, "done", raise_tool_errors=False))
    stream = MemoryStream()
    agent = Agent("test", config=config, tools=[work])
    task = asyncio.create_task(agent.ask("Run work", stream=stream))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        clock.tick(31)
        reply = await task
        assert reply.body == "done"
        assert not settled.is_set()
    finally:
        release.set()

    assert await asyncio.to_thread(settled.wait, 5)
    expected = ToolErrorEvent.from_call(call, TimeoutError("Tool 'work' timed out after 30 seconds"))
    _, follow_up = config.calls
    assert follow_up.messages[-1] == ToolResultsEvent([expected])
    assert await stream.history.where(ToolResultEvent).all() == [expected]


@pytest.mark.asyncio
async def test_caller_cancellation_propagates() -> None:
    gate = Gate()
    settled = asyncio.Event()

    @tool(timeout=60)
    async def work() -> str:
        try:
            await gate.pause()
            return "released"
        finally:
            settled.set()

    config = TrackingConfig(TestConfig(ToolCallEvent(name="work"), "done", raise_tool_errors=False))
    agent = Agent("test", config=config, tools=[work])
    task = asyncio.create_task(agent.ask("Run work"))
    await gate.wait_until_running()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert gate.cancelled
    assert settled.is_set()
    assert len(config.calls) == 1


@pytest.mark.asyncio
async def test_tool_raised_timeout_keeps_original_message() -> None:
    @tool(timeout=1)
    def work() -> str:
        raise TimeoutError("upstream request timed out")

    agent = Agent("test", config=TestConfig(ToolCallEvent(name="work")), tools=[work])
    with pytest.raises(TimeoutError, match="^upstream request timed out$"):
        await agent.ask("Run work")


@pytest.mark.asyncio
async def test_timeout_starts_after_tool_middleware(clock: FrozenDateTimeFactory) -> None:
    gate = Gate()

    async def wait_in_middleware(call_next: ToolExecution, event: ToolCallEvent, context: Context) -> ToolResultType:
        await gate.pause()
        return await call_next(event, context)

    @tool(timeout=30, middleware=[wait_in_middleware])
    def work() -> str:
        return "ok"

    call = ToolCallEvent(name="work")
    config = TrackingConfig(TestConfig(call, "done"))
    agent = Agent("test", config=config, tools=[work])
    task = asyncio.create_task(agent.ask("Run work"))
    try:
        await gate.wait_until_running()
        # Waiting in middleware longer than the tool deadline must not consume it.
        clock.tick(31)
    finally:
        gate.release()
        reply = await task
    assert reply.body == "done"
    _, follow_up = config.calls
    assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "ok")])
