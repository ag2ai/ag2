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
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TaskFailed,
    TextInput,
    ToolCallEvent,
    ToolResult,
    ToolResultsEvent,
)
from ag2.exceptions import HumanInputError, HumanInputFailedError, HumanInputNotProvidedError, HumanInputTimeoutError
from ag2.hitl import HumanHook
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.subagents import background_agent_tool


async def _failing_hook(event: HumanInputRequest) -> str:
    raise RuntimeError("private hook diagnostic")


async def _unresponsive_hook(event: HumanInputRequest) -> str:
    await asyncio.Event().wait()
    raise AssertionError("the input request should time out")


@pytest.mark.asyncio
class TestBackgroundDelivery:
    async def test_delivery_via_enqueue(self) -> None:
        """Background tool returns a task id; its enqueued result lands in the
        inbox before the next LLM call thanks to a follow-up tool that polls
        until the bg subagent has delivered its message."""

        @tool
        async def wait_for_bg(ctx: Context) -> str:
            """Yield until the background subagent's message has been drained."""
            for _ in range(300):
                events = list(await ctx.stream.history.get_events())
                drained = [e for e in events if isinstance(e, DrainedModelRequest)]
                if any("Research findings." in p.content for r in drained for p in r.parts if hasattr(p, "content")):
                    return "ok"
                if ctx.pending_messages:
                    return "ok"
                await asyncio.sleep(0.01)
            raise AssertionError("background never delivered")

        researcher = Agent(
            "researcher",
            config=TestConfig(ModelResponse(ModelMessage("Research findings."))),
        )

        bg_tool = background_agent_tool(
            researcher,
            description="Run researcher in the background.",
        )

        orchestrator = Agent(
            "orchestrator",
            config=TestConfig(
                ToolCallEvent(name="background_task_researcher", arguments='{"objective": "Find X"}'),
                ToolCallEvent(name="wait_for_bg", arguments="{}"),
                ModelResponse(ModelMessage("Final reply incorporating research.")),
            ),
            tools=[bg_tool, wait_for_bg],
        )

        reply = await asyncio.wait_for(orchestrator.ask("What's X?"), timeout=3.0)

        assert reply.body == "Final reply incorporating research."

        events = list(await reply.context.stream.history.get_events())
        drained = [e for e in events if isinstance(e, DrainedModelRequest)]
        assert any("Research findings." in p.content for r in drained for p in r.parts if hasattr(p, "content"))

    async def test_enqueue_merges_multiple_calls(self) -> None:
        """Multiple ctx.enqueue() calls coalesce into a single DrainedModelRequest."""

        @tool
        async def double_enqueue(ctx: Context) -> str:
            """Test tool that enqueues two messages."""
            ctx.enqueue("first part")
            ctx.enqueue("second part")
            return "queued"

        agent = Agent(
            "agent",
            config=TestConfig(
                ToolCallEvent(name="double_enqueue", arguments="{}"),
                ModelResponse(ModelMessage("Done.")),
            ),
            tools=[double_enqueue],
        )

        reply = await agent.ask("go")

        events = list(await reply.context.stream.history.get_events())
        drained = [e for e in events if isinstance(e, DrainedModelRequest)]
        assert drained == [DrainedModelRequest([TextInput("first part"), TextInput("second part")])]

    async def test_background_does_not_block_ask(self) -> None:
        """spawn_background is fire-and-forget — ask returns without waiting for
        the task to complete."""
        bg_started = asyncio.Event()
        bg_finished = asyncio.Event()

        async def long_bg() -> None:
            bg_started.set()
            try:
                await asyncio.sleep(5)
            finally:
                bg_finished.set()

        @tool
        async def fire_and_forget(ctx: Context) -> str:
            ctx.spawn_background(long_bg())
            return "started"

        agent = Agent(
            "agent",
            config=TestConfig(
                ToolCallEvent(name="fire_and_forget", arguments="{}"),
                ModelResponse(ModelMessage("done")),
            ),
            tools=[fire_and_forget],
        )

        reply = await asyncio.wait_for(agent.ask("go"), timeout=1.0)

        assert reply.body == "done"
        assert bg_started.is_set()
        # ask returned without awaiting the long-running bg task.
        assert not bg_finished.is_set()

    async def test_background_exception_is_logged_not_raised(self, caplog: pytest.LogCaptureFixture) -> None:
        """An exception inside a spawn_background coroutine is captured by the
        done-callback (logged) instead of propagating out of ask()."""

        bg_failed = asyncio.Event()

        async def failing_bg() -> None:
            try:
                raise ValueError("background boom")
            finally:
                bg_failed.set()

        @tool
        async def start_failing(ctx: Context) -> str:
            ctx.spawn_background(failing_bg())
            return "started"

        agent = Agent(
            "agent",
            config=TestConfig(
                ToolCallEvent(name="start_failing", arguments="{}"),
                ModelResponse(ModelMessage("ok")),
            ),
            tools=[start_failing],
        )

        with caplog.at_level("ERROR", logger="ag2.context"):
            # Generous: the bound only turns a hang into a failure, and a 1s one
            # timed out on loaded CI runners.
            reply = await asyncio.wait_for(agent.ask("go"), timeout=10.0)

        # Give the done-callback a chance to fire after the task raised.
        await asyncio.wait_for(bg_failed.wait(), timeout=10.0)
        await asyncio.sleep(0)

        assert reply.body == "ok"
        assert any(
            "background boom" in rec.message or "Background task raised" in rec.message for rec in caplog.records
        )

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
        listener_ready = asyncio.Event()

        @tool
        async def ask_human(ctx: Context) -> str:
            await listener_ready.wait()
            return await ctx.input("Which one?", timeout=0.2)

        @tool
        async def wait_for_bg(ctx: Context) -> str:
            # Subscribe before the worker asks so a fast failure can't race the wait.
            async with ctx.stream.get(MessageEnqueued) as enqueued:
                listener_ready.set()
                await enqueued
            return "ok"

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
        assert started.result == ToolResult(f"Background task started: {failure.task_id}")
        # Compare every request part so a separate diagnostic or duplicate also fails.
        assert [part for message in final_input if isinstance(message, ModelRequest) for part in message.parts] == [
            TextInput("What's X?"),
            TextInput(f"Background task {failure.task_id} (Find X) failed:\nRequired human input was unavailable."),
        ]

    async def test_human_input_failure_after_parent_returns_reaches_next_ask(self) -> None:
        stream = MemoryStream()
        parent_returned = asyncio.Event()

        @tool
        async def ask_human(ctx: Context) -> str:
            await parent_returned.wait()
            return await ctx.input("Which one?", timeout=1.0)

        researcher = Agent(
            "researcher", config=TestConfig(ToolCallEvent("ask_human")), tools=[ask_human], hitl_hook=_failing_hook
        )
        start = ToolCallEvent("background_task_researcher", arguments='{"objective": "Find X"}')
        config = TrackingConfig(TestConfig(start, "Started.", "Done."))
        orchestrator = Agent(
            "orchestrator",
            config=config,
            tools=[background_agent_tool(researcher, description="Run researcher in the background.")],
        )

        async with asyncio.timeout(10):
            first = await orchestrator.ask("What's X?", stream=stream)
            assert first.body == "Started."
            async with stream.get(TaskFailed) as failed, stream.get(MessageEnqueued) as enqueued:
                parent_returned.set()
                failure = await failed
                await enqueued
            await first.ask("Any news?")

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
    async def test_enqueue_outside_ask_does_not_raise(self) -> None:
        """ctx.enqueue outside a live ask() silently appends to the inbox; no
        runtime check guards it."""
        ctx = Context(stream=MemoryStream())

        ctx.enqueue("hello")

        assert ctx.pending_messages == [ModelRequest([TextInput("hello")], origin="service")]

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
        bg_delivered = asyncio.Event()

        async def deliver_later(ctx: Context) -> None:
            # Yield, then enqueue *after* the first ask returns. The result
            # sits in stream.pending_messages until the second ask picks it up.
            await asyncio.sleep(0.05)
            ctx.enqueue("late bg result")
            bg_delivered.set()

        @tool
        async def start_bg(ctx: Context) -> str:
            ctx.spawn_background(deliver_later(ctx))
            return "started"

        first_config = TestConfig(
            ToolCallEvent(name="start_bg", arguments="{}"),
            ModelResponse(ModelMessage("kicked off bg")),
        )
        second_config = TestConfig(ModelResponse(ModelMessage("got it")))

        agent = Agent("agent", config=first_config, tools=[start_bg])

        first = await asyncio.wait_for(agent.ask("go", stream=stream), timeout=1.0)
        assert first.body == "kicked off bg"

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
        events = list(await second.context.stream.history.get_events())
        requests = [e for e in events if isinstance(e, ModelRequest)]
        merged = requests[-1]
        contents = [p.content for p in merged.parts if hasattr(p, "content")]
        assert "late bg result" in contents
        assert "anything?" in contents
        # Order: bg leftover prepended before the new user message.
        assert contents.index("late bg result") < contents.index("anything?")
