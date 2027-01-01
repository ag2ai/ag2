# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest
from dirty_equals import IsList

from ag2 import Agent, Context, MemoryStream, testing
from ag2.events import BaseEvent, ModelMessage, ToolCallEvent
from ag2.watch import CadenceWatch, CronWatch


@pytest.mark.asyncio
class TestCadenceWatchTimeTrigger:
    async def test_collects_events_in_window(self) -> None:
        # arrange stream
        stream = MemoryStream()
        batches: list[list[BaseEvent]] = []

        async def callback(events: list[BaseEvent], ctx: Context) -> None:
            batches.append(events)

        watch = CadenceWatch(max_wait=0.01, condition=ToolCallEvent)
        watch.arm(stream, callback)

        # arrange agent
        tool_calls = [
            ToolCallEvent(name="t1", arguments="{}"),
            ToolCallEvent(name="t2", arguments="{}"),
        ]

        agent = Agent(
            "test-agent",
            config=testing.TestConfig(tool_calls, "Done"),
        )

        @agent.tool
        def t1(): ...
        @agent.tool
        def t2(): ...

        # act
        await agent.ask("Hello, world!", stream=stream)
        await asyncio.sleep(0.02)

        # assert
        assert batches == [
            IsList(*tool_calls, check_order=False),
        ]

    async def test_ignores_non_matching(self) -> None:
        stream = MemoryStream()
        batches: list = []

        async def callback(events, ctx):
            batches.append(events)

        watch = CadenceWatch(max_wait=0.01, condition=ToolCallEvent)
        watch.arm(stream, callback)

        agent = Agent("test-agent", config=testing.TestConfig("Done"))
        await agent.ask("Hello", stream=stream)
        await asyncio.sleep(0.02)

        assert len(batches) == 0

    async def test_disarm_cancels_timer(self) -> None:
        stream = MemoryStream()
        batches: list = []

        async def callback(events, ctx):
            batches.append(events)

        watch = CadenceWatch(max_wait=0.01)
        watch.arm(stream, callback)
        watch.disarm()

        agent = Agent("test-agent", config=testing.TestConfig("Done"))
        await agent.ask("Hello", stream=stream)
        await asyncio.sleep(0.02)

        assert len(batches) == 0

    async def test_disarm_resets_armed_flag(self) -> None:
        stream = MemoryStream()

        async def callback(events, ctx):
            pass

        watch = CadenceWatch(max_wait=1.0)
        watch.arm(stream, callback)
        assert watch.is_armed

        watch.disarm()
        assert not watch.is_armed


@pytest.mark.asyncio
async def test_cron_watch_arm_and_disarm() -> None:
    stream = MemoryStream()

    async def callback(events, ctx):
        pass

    watch = CronWatch("0 9 * * MON")
    watch.arm(stream, callback)
    assert watch.is_armed

    watch.disarm()
    assert not watch.is_armed


@pytest.mark.asyncio
class TestCadenceWatchRearm:
    async def test_rearm_on_same_stream_replaces_subscription(self) -> None:
        stream = MemoryStream()
        ctx = Context(stream=stream)
        watch = CadenceWatch(n=1, condition=ModelMessage)
        previous: list[BaseEvent] = []
        received: list[BaseEvent] = []

        async def old_callback(events, _ctx):
            previous.extend(events)

        async def callback(events, _ctx):
            received.extend(events)

        watch.arm(stream, old_callback)
        watch.arm(stream, callback)
        try:
            event = ModelMessage("once")
            await ctx.send(event)
            assert previous == []
            assert received == [event]
            watch.disarm()
            await ctx.send(ModelMessage("after disarm"))
            assert received == [event]
        finally:
            watch.disarm()

    async def test_callback_can_rearm_watch_and_receive_new_stream_event(self) -> None:
        first, second = MemoryStream(), MemoryStream()
        first_ctx, second_ctx = Context(stream=first), Context(stream=second)
        watch = CadenceWatch(n=1, condition=ModelMessage)
        received: list[BaseEvent] = []
        fresh = ModelMessage("new stream")

        async def callback(events, _ctx):
            received.extend(events)

        async def move_watch(events, _ctx):
            received.extend(events)
            watch.arm(second, callback)
            await second_ctx.send(fresh)

        watch.arm(first, move_watch)
        try:
            initial = ModelMessage("old stream")
            await first_ctx.send(initial)
            await first_ctx.send(ModelMessage("after moving"))
            assert received == [initial, fresh]
        finally:
            watch.disarm()

    async def test_rearm_during_dispatch_ignores_stale_subscription(self) -> None:
        first, second = MemoryStream(), MemoryStream()
        first_ctx, second_ctx = Context(stream=first), Context(stream=second)
        watch = CadenceWatch(n=1, condition=ModelMessage)
        received: list[BaseEvent] = []

        async def callback(events, _ctx):
            received.extend(events)

        async def move_watch(_event):
            watch.arm(second, callback)

        # The stream snapshots subscribers before dispatching. This earlier
        # callback rearms the watch before the old subscription is invoked.
        first.subscribe(move_watch)
        watch.arm(first, callback)
        try:
            await first_ctx.send(ModelMessage("old stream"))
            assert received == []
            event = ModelMessage("new stream")
            await second_ctx.send(event)
            assert received == [event]
        finally:
            watch.disarm()

    async def test_rearm_discards_buffer_and_cancels_old_timer(self) -> None:
        first, second = MemoryStream(), MemoryStream()
        first_ctx, second_ctx = Context(stream=first), Context(stream=second)
        fired = asyncio.Event()
        batches: list[list[BaseEvent]] = []

        async def callback(events, _ctx):
            batches.append(events)
            fired.set()

        watch = CadenceWatch(n=2, max_wait=0.02, condition=ModelMessage)
        watch.arm(first, callback)
        try:
            await first_ctx.send(ModelMessage("old batch"))
            watch.arm(second, callback)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(fired.wait(), timeout=0.1)
            new_event = ModelMessage("new batch")
            await second_ctx.send(new_event)
            await asyncio.wait_for(fired.wait(), timeout=1)
            assert batches == [[new_event]]
        finally:
            watch.disarm()

    async def test_rearm_from_timer_callback_finishes_and_uses_new_batch(self) -> None:
        first, second = MemoryStream(), MemoryStream()
        first_ctx, second_ctx = Context(stream=first), Context(stream=second)
        original_done, new_done = asyncio.Event(), asyncio.Event()
        batches: list[list[BaseEvent]] = []
        contexts: list[Context] = []
        timer_tasks: list[asyncio.Task | None] = []
        fresh = ModelMessage("new batch")

        async def callback(events, ctx):
            batches.append(events)
            contexts.append(ctx)
            timer_tasks.append(asyncio.current_task())
            new_done.set()

        async def rearm(events, ctx):
            batches.append(events)
            contexts.append(ctx)
            timer_tasks.append(asyncio.current_task())
            watch.arm(second, callback)
            await second_ctx.send(fresh)
            await asyncio.sleep(0)
            original_done.set()

        watch = CadenceWatch(max_wait=0.02, condition=ModelMessage)
        watch.arm(first, rearm)
        try:
            initial = ModelMessage("old batch")
            await first_ctx.send(initial)
            await asyncio.wait_for(original_done.wait(), timeout=1)
            await asyncio.wait_for(new_done.wait(), timeout=1)
            assert batches == [[initial], [fresh]]
            assert contexts[0].stream is first and contexts[1].stream is second
            assert timer_tasks[0] is not timer_tasks[1]
        finally:
            watch.disarm()
