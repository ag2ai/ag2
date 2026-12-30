# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

from ag2 import Agent, Context, MemoryStream, tool
from ag2.events import (
    DrainedModelRequest,
    HumanInputRequest,
    MessageEnqueued,
    ModelRequest,
    TaskCompleted,
    TaskFailed,
    TextInput,
    ToolCallEvent,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.exceptions import HumanInputError, HumanInputFailedError, HumanInputNotProvidedError, HumanInputTimeoutError
from ag2.hitl import HumanHook
from ag2.testing import Gate, TestConfig, TrackingConfig
from ag2.tools.subagents import background_agent_tool


async def _failing_hook(event: HumanInputRequest) -> str:
    raise RuntimeError("private hook diagnostic")


async def _unresponsive_hook(event: HumanInputRequest) -> str:
    await asyncio.Event().wait()
    raise AssertionError("the input request should time out")


async def _await_delivery(ctx: Context, gate: Gate) -> str:
    """Subscribe before releasing the worker so a fast delivery cannot race the wait."""
    await gate.wait_until_running()
    async with ctx.stream.get(MessageEnqueued) as enqueued:
        gate.release()
        await enqueued
    return "ok"


@pytest.mark.asyncio
class TestBackgroundDelivery:
    @pytest.mark.parametrize("fail", [False, True], ids=["completed", "failed"])
    async def test_delivery_via_enqueue(self, fail: bool) -> None:
        """The parent sees the task ID first and a single outcome after the worker finishes."""
        gate = Gate()

        @tool
        async def wait_for_bg(ctx: Context) -> str:
            return await _await_delivery(ctx, gate)

        researcher = Agent(
            "researcher",
            config=TestConfig(gate, ConnectionError("offline") if fail else "Research findings."),
        )

        bg_tool = background_agent_tool(
            researcher,
            description="Run researcher in the background.",
        )

        start = ToolCallEvent("background_task_researcher", arguments='{"objective": "Find X"}')
        config = TrackingConfig(TestConfig(start, ToolCallEvent("wait_for_bg"), "Final reply incorporating research."))
        orchestrator = Agent(
            "orchestrator",
            config=config,
            tools=[bg_tool, wait_for_bg],
        )

        reply = await asyncio.wait_for(orchestrator.ask("What's X?"), timeout=3.0)

        assert reply.body == "Final reply incorporating research."

        if fail:
            [failure] = await reply.history.where(TaskFailed).all()
            assert isinstance(failure.error, ConnectionError)
            assert not await reply.history.where(TaskCompleted).all()
            task_id, outcome = failure.task_id, "failed:\noffline"
        else:
            [completed] = await reply.history.where(TaskCompleted).all()
            assert not await reply.history.where(TaskFailed).all()
            task_id, outcome = completed.task_id, "completed:\nResearch findings."
        _, waiting, final = config.calls
        assert waiting.input_texts == ("What's X?",)
        assert ToolResultEvent.from_call(start, f"Background task started: {task_id}") in waiting.messages
        assert [message for message in final.messages if isinstance(message, DrainedModelRequest)] == [
            DrainedModelRequest([TextInput(f"Background task {task_id} (Find X) {outcome}")])
        ]
        assert reply.context.pending_messages == []

    async def test_enqueue_merges_multiple_calls(self) -> None:
        """Multiple ctx.enqueue() calls coalesce into a single DrainedModelRequest."""

        @tool
        async def double_enqueue(ctx: Context) -> str:
            """Test tool that enqueues two messages."""
            ctx.enqueue("first part")
            ctx.enqueue("second part")
            return "queued"

        config = TrackingConfig(TestConfig(ToolCallEvent("double_enqueue"), "Done."))
        agent = Agent("agent", config=config, tools=[double_enqueue])

        reply = await agent.ask("go")

        assert reply.context.pending_messages == []
        drained = [e for e in config.calls[-1].messages if isinstance(e, DrainedModelRequest)]
        assert drained == [DrainedModelRequest([TextInput("first part"), TextInput("second part")])]

    async def test_background_does_not_block_ask(self) -> None:
        """spawn_background is fire-and-forget — ask returns without waiting for
        the task to complete."""
        gate = Gate()
        bg_finished = asyncio.Event()

        async def long_bg() -> None:
            try:
                await gate.pause()
            finally:
                bg_finished.set()

        @tool
        async def fire_and_forget(ctx: Context) -> str:
            ctx.spawn_background(long_bg())
            return "started"

        agent = Agent(
            "agent",
            config=TestConfig(ToolCallEvent("fire_and_forget"), "done"),
            tools=[fire_and_forget],
        )

        try:
            reply = await asyncio.wait_for(agent.ask("go"), timeout=1.0)
            assert reply.body == "done"
            await gate.wait_until_running()
            assert gate.running == 1
            assert not bg_finished.is_set()
        finally:
            gate.release()
        await asyncio.wait_for(bg_finished.wait(), timeout=1.0)

    async def test_background_exception_is_logged_not_raised(self, caplog: pytest.LogCaptureFixture) -> None:
        """An exception inside a spawn_background coroutine is captured by the
        done-callback (logged) instead of propagating out of ask()."""

        finished = asyncio.Event()

        async def failing_bg() -> None:
            raise ValueError("background boom")

        @tool
        async def start_failing(ctx: Context) -> str:
            task = ctx.spawn_background(failing_bg())
            task.add_done_callback(lambda _: finished.set())
            return "started"

        agent = Agent(
            "agent",
            config=TestConfig(ToolCallEvent("start_failing"), "ok"),
            tools=[start_failing],
        )

        with caplog.at_level("ERROR", logger="ag2.context"):
            # Generous: the bound only turns a hang into a failure, and a 1s one
            # timed out on loaded CI runners.
            reply = await asyncio.wait_for(agent.ask("go"), timeout=10.0)

            await asyncio.wait_for(finished.wait(), timeout=10.0)

        assert reply.body == "ok"
        assert "ValueError: background boom" in caplog.text

    @pytest.mark.parametrize(
        ("hook", "error_type"),
        [
            (None, HumanInputNotProvidedError),
            (_failing_hook, HumanInputFailedError),
            (_unresponsive_hook, HumanInputTimeoutError),
        ],
    )
    async def test_human_input_failure_is_delivered_to_parent(
        self, hook: HumanHook | None, error_type: type[HumanInputError]
    ) -> None:
        """Observers see the exception; the parent model gets only the task outcome."""
        stream = MemoryStream()
        gate = Gate()

        @tool
        async def ask_human(ctx: Context) -> str:
            await gate.pause()
            return await ctx.input("Which one?", timeout=0.2)

        @tool
        async def wait_for_bg(ctx: Context) -> str:
            return await _await_delivery(ctx, gate)

        researcher = Agent(
            "researcher", config=TestConfig(ToolCallEvent("ask_human")), tools=[ask_human], hitl_hook=hook
        )
        start = ToolCallEvent("background_task_researcher", arguments='{"objective": "Find X"}')
        config = TrackingConfig(TestConfig(start, ToolCallEvent("wait_for_bg"), "Final reply."))
        orchestrator = Agent(
            "orchestrator",
            config=config,
            tools=[background_agent_tool(researcher, description="Run researcher in the background."), wait_for_bg],
        )

        async with asyncio.timeout(10), stream.get(TaskFailed) as failed:
            reply = await orchestrator.ask("What's X?", stream=stream)
            failure = await failed

        assert reply.body == "Final reply."
        assert isinstance(failure.error, error_type)
        if isinstance(failure.error, HumanInputFailedError):
            assert str(failure.error.cause) == "private hook diagnostic"

        final_input = config.calls[-1].messages
        [started] = [
            result
            for message in final_input
            if isinstance(message, ToolResultsEvent)
            for result in message.results
            if result.parent_id == start.id
        ]
        assert started == ToolResultEvent.from_call(start, f"Background task started: {failure.task_id}")
        assert not await reply.history.where(TaskCompleted).all()
        # Compare every request part so a separate diagnostic or duplicate also fails.
        assert [part for message in final_input if isinstance(message, ModelRequest) for part in message.parts] == [
            TextInput("What's X?"),
            TextInput(f"Background task {failure.task_id} (Find X) failed:\nRequired human input was unavailable."),
        ]

    async def test_human_input_failure_after_parent_returns_reaches_next_ask(self) -> None:
        stream = MemoryStream()
        gate = Gate()

        @tool
        async def ask_human(ctx: Context) -> str:
            await gate.pause()
            return await ctx.input("Which one?", timeout=1.0)

        researcher = Agent(
            "researcher", config=TestConfig(ToolCallEvent("ask_human")), tools=[ask_human], hitl_hook=_failing_hook
        )
        start = ToolCallEvent("background_task_researcher", arguments='{"objective": "Find X"}')
        config = TrackingConfig(TestConfig(start, "Started.", "Done.", persistent=True))
        orchestrator = Agent(
            "orchestrator",
            config=config,
            tools=[background_agent_tool(researcher, description="Run researcher in the background.")],
        )

        async with asyncio.timeout(10):
            first = await orchestrator.ask("What's X?", stream=stream)
            assert first.body == "Started."
            await gate.wait_until_running(timeout=10)
            async with stream.get(TaskFailed) as failed, stream.get(MessageEnqueued) as enqueued:
                gate.release()
                failure = await failed
                await enqueued
            second = await first.ask("Any news?")
            assert second.body == "Done."

        assert isinstance(failure.error, HumanInputFailedError)
        requests = [message for message in config.calls[-1].messages if isinstance(message, ModelRequest)]
        assert requests == [
            ModelRequest([TextInput("What's X?")]),
            ModelRequest([
                TextInput(f"Background task {failure.task_id} (Find X) failed:\nRequired human input was unavailable."),
                TextInput("Any news?"),
            ]),
        ]
        assert stream.pending_messages == []


@pytest.mark.asyncio
class TestLifecycle:
    async def test_enqueue_outside_ask_reaches_the_next_turn(self, context: Context) -> None:
        config = TrackingConfig(TestConfig("done"))
        agent = Agent("agent", config=config)
        context.enqueue("hello")
        [pending] = context.pending_messages
        assert pending.origin == "service"
        assert pending.parts == [TextInput("hello")]

        await agent.ask("go", stream=context.stream)

        assert config.calls[0].input_texts == ("hello", "go")
        assert context.pending_messages == []

    async def test_pending_messages_initialized_empty(self) -> None:
        """A turn without background work leaves the inbox empty."""
        agent = Agent("agent", config=TestConfig("hi"))

        reply = await agent.ask("hi")

        assert reply.context.pending_messages == []

    async def test_stream_inbox_persists_across_asks(self) -> None:
        """Inbox lives on the stream: a message enqueued from a background task
        that finishes after the first ``ask`` returned gets merged into the
        next ``ask`` on the same stream — the LLM sees both as one user turn."""

        stream = MemoryStream()
        gate = Gate()
        bg_delivered = asyncio.Event()

        async def deliver_later(ctx: Context) -> None:
            await gate.pause()
            ctx.enqueue("late bg result")
            bg_delivered.set()

        @tool
        async def start_bg(ctx: Context) -> str:
            ctx.spawn_background(deliver_later(ctx))
            return "started"

        first_config = TestConfig(ToolCallEvent("start_bg"), "kicked off bg")
        second_config = TrackingConfig(TestConfig("got it"))

        agent = Agent("agent", config=first_config, tools=[start_bg])

        try:
            first = await asyncio.wait_for(agent.ask("go", stream=stream), timeout=1.0)
            assert first.body == "kicked off bg"
            await gate.wait_until_running(timeout=1.0)
        finally:
            gate.release()

        # Bg runs in the background; wait for it to enqueue post-return.
        await asyncio.wait_for(bg_delivered.wait(), timeout=1.0)
        assert stream.pending_messages == [ModelRequest([TextInput("late bg result")], origin="service")]

        # Second ask on the same stream picks up the leftover and merges it
        # into the initial ModelRequest.
        second = await asyncio.wait_for(
            agent.ask("anything?", stream=stream, config=second_config),
            timeout=1.0,
        )
        assert second.body == "got it"

        # The merged request from the second ask carries both the leftover
        # bg message and the new user msg as parts of one ModelRequest.
        [call] = second_config.calls
        assert [e for e in call.messages if isinstance(e, ModelRequest)] == [
            ModelRequest([TextInput("go")]),
            ModelRequest([TextInput("late bg result"), TextInput("anything?")]),
        ]
        assert stream.pending_messages == []
