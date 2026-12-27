# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Contract for ``Agent.run`` — the observable counterpart to ``Agent.ask``.

``run`` opens a turn *scope* and yields an ``AgentRun`` handle. The turn does
not advance until the caller drives it; while it drives, every event flows
through ``run.stream``, so observation is push-based (subscribe a callback, or
attach ``observers=``).

* ``await run.result()`` — drive inline and get the authoritative, idempotent
  ``AgentReply``; cancelling that await (e.g. a timeout) cancels the turn inline.
* ``run.start()`` — drive in a scope-owned background task; ``result()`` then
  awaits it, and leaving the block cancels it if still running.
* ``run.stream`` — the underlying stream; subscribe to observe the turn live.

See docs/adr/0008-agent-run-turn-is-scoped-to-its-context-manager.md and its
amendment docs/adr/0009-agent-run-start-drives-in-background.md.
"""

import asyncio

import pytest
from pydantic import BaseModel

from ag2 import Agent, Context, ToolResult, tool
from ag2.events import (
    BaseEvent,
    ClientToolCallEvent,
    MessageEnqueued,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.stream import MemoryStream
from ag2.testing import Gate, TestConfig, TrackingConfig
from ag2.tools.types import ClientTool


@pytest.mark.asyncio
class TestResult:
    async def test_reply_run_continues_conversation(self) -> None:
        config = TrackingConfig(TestConfig("first", "second"))
        agent = Agent("runner", config=config)

        async with agent.run("Hi!") as run:
            first = await run.result()
        assert first.body == "first"

        async with first.run("again") as run2:
            second = await run2.result()

        assert second.body == "second"
        assert second.context is first.context
        _, follow_up = config.calls
        assert follow_up.messages == (
            ModelRequest.ensure_request(["Hi!"]),
            first.response,
            ModelRequest.ensure_request(["again"]),
        )

    async def test_cancelling_result_cancels_turn_inline(self) -> None:
        gate = Gate()
        agent = Agent("runner", config=TestConfig(ToolCallEvent(name="pause"), "unreachable"), tools=[gate.pause])

        async with agent.run("Hi!") as run:
            # result() drives the turn inline; cancel it only once the tool is in
            # flight, so the assertion is about propagation, not turn-startup speed.
            result_task = asyncio.ensure_future(run.result())
            await gate.wait_until_running()
            result_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await result_task

            assert gate.cancelled, "result() cancellation must propagate before the run scope exits"

    async def test_returns_the_same_reply_on_repeated_awaits(self) -> None:
        agent = Agent("runner", config=TestConfig("hello"))

        async with agent.run("Hi!") as run:
            first = await run.result()
            second = await run.result()

        assert first is second
        assert first.body == "hello"

    async def test_reraises_turn_failure(self) -> None:
        @tool
        async def explode() -> str:
            """Always raises."""
            raise RuntimeError("tool blew up")

        agent = Agent(
            "runner",
            config=TestConfig(
                ToolCallEvent(name="explode", arguments="{}"),
                "unreachable",
            ),
            tools=[explode],
        )

        with pytest.raises(RuntimeError, match="tool blew up"):
            async with agent.run("Hi!") as run:
                await run.result()

    async def test_content_validates_against_schema(self) -> None:
        class Answer(BaseModel):
            value: int

        agent = Agent(
            "runner",
            config=TestConfig('{"value": 42}'),
            response_schema=Answer,
        )

        async with agent.run("Hi!") as run:
            content = await (await run.result()).content()

        assert content == Answer(value=42)


@pytest.mark.asyncio
class TestEnqueue:
    async def test_forwards_to_stream_inbox(self) -> None:
        agent = Agent("runner", config=TestConfig("ok"))

        async with agent.run("Hi!") as run:
            run.enqueue("queued")
            via_handle = list(run.stream.pending_messages)
            await run.result()

        assert via_handle == [ModelRequest.ensure_request(["queued"])]

    async def test_before_result_merges_into_first_model_call(self) -> None:
        config = TrackingConfig(TestConfig("answer"))
        agent = Agent("runner", config=config)

        async with agent.run("Hi!") as run:
            run.enqueue("extra context")
            result = await run.result()

        [first] = config.calls
        assert first.messages == (ModelRequest.ensure_request(["extra context", "Hi!"]),)
        assert result.body == "answer"

    async def test_during_turn_is_consumed_by_the_same_turn(self) -> None:
        config = TrackingConfig(TestConfig(ToolCallEvent(name="ping"), "done"))
        agent = Agent("runner", config=config, tools=[tool(lambda: "pong", name="ping")])

        async with agent.run("Hi!") as run:

            @run.stream.where(ToolResultEvent).subscribe
            async def inject(_event: ToolResultEvent) -> None:
                run.enqueue("injected message")

            await run.result()

        first, follow_up = config.calls
        assert first.input_texts == ("Hi!",)
        assert follow_up.input_texts == ("Hi!", "injected message")

    async def test_during_a_final_tool_result_waits_for_the_next_turn(self) -> None:
        @tool
        def escalate() -> ToolResult:
            """Hand the ticket to a person."""
            return ToolResult("Ticket escalated.", final=True)

        config = TrackingConfig(TestConfig(ToolCallEvent(name="escalate", arguments="{}"), "Your order shipped."))
        agent = Agent("runner", config=config, tools=[escalate])

        async with agent.run("I need a person.") as run:

            @run.stream.where(ToolResultEvent).subscribe
            async def inject(_event: BaseEvent) -> None:
                run.enqueue("What about my order?")

            reply = await run.result()

        assert reply.body == "Ticket escalated."
        assert len(config.calls) == 1

        await reply.ask("Thanks!")

        _, follow_up = config.calls
        assert follow_up.messages[-1] == ModelRequest.ensure_request(["What about my order?", "Thanks!"])

    async def test_during_a_client_handoff_waits_for_the_client_result(self) -> None:
        pick_file = ClientTool(
            schema={"function": {"name": "pick_file", "description": "Pick a file.", "parameters": {}}}
        )
        handed_off = ToolCallEvent(name="pick_file", arguments="{}")
        config = TrackingConfig(TestConfig(handed_off))
        agent = Agent("runner", config=config, tools=[pick_file])

        async with agent.run("Attach my invoice.") as run:

            @run.stream.where(ClientToolCallEvent).subscribe
            async def inject(_event: BaseEvent) -> None:
                run.enqueue("What about my order?")

            reply = await run.result()

        assert reply.response.tool_calls == ToolCallsEvent([handed_off])
        assert len(config.calls) == 1

        # The client runs the call and resumes the turn on the same stream. A
        # fresh agent serves the resume, as A2A and AG-UI build one per request.
        resumed_config = TrackingConfig(TestConfig("Your order shipped."))
        resumed_agent = Agent("runner", config=resumed_config, tools=[pick_file])
        picked = ToolResultsEvent([ToolResultEvent.from_call(handed_off, "invoice.pdf")])
        history = await run.stream.history.get_events()

        resumed = await resumed_agent.resume(*history, picked, stream=run.stream)

        assert resumed.body == "Your order shipped."
        # The queued message reaches the model after the client's result.
        [call] = resumed_config.calls
        *_, client_result, queued = call.messages
        assert client_result == picked
        assert isinstance(queued, ModelRequest)
        assert queued.parts == [TextInput("What about my order?")]

    async def test_announces_the_message_without_persisting_the_announcement(self) -> None:
        agent = Agent("runner", config=TestConfig("ok"))
        announced = asyncio.Event()

        async with agent.run("Hi!") as run:

            @run.stream.where(MessageEnqueued).subscribe
            async def on_enqueued(_event: MessageEnqueued) -> None:
                announced.set()

            run.enqueue("queued")
            await asyncio.wait_for(announced.wait(), timeout=1.0)
            reply = await run.result()

        events = await reply.history.get_events()
        assert not any(isinstance(e, MessageEnqueued) for e in events)

    async def test_announces_from_a_sync_tool(self) -> None:
        stream = MemoryStream()
        announced = asyncio.Event()

        @stream.where(MessageEnqueued).subscribe
        async def on_enqueued(_event: MessageEnqueued) -> None:
            announced.set()

        @tool
        def queue_note(ctx: Context) -> str:
            """Enqueue a note from a worker thread."""
            ctx.enqueue("note")
            return "queued"

        agent = Agent(
            "runner",
            config=TestConfig(ToolCallEvent(name="queue_note", arguments="{}"), "done"),
            tools=[queue_note],
        )

        reply = await agent.ask("Hi!", stream=stream)
        await asyncio.wait_for(announced.wait(), timeout=1.0)

        assert reply.body == "done"


@pytest.mark.asyncio
class TestStart:
    async def test_drives_in_background_and_result_returns_reply(self) -> None:
        tool_call = ToolCallEvent(name="ping", arguments="{}")
        agent = Agent(
            "runner",
            config=TestConfig(tool_call, "done"),
            tools=[tool(lambda: "pong", name="ping")],
        )

        seen: list[BaseEvent] = []
        async with agent.run("Hi!") as run:
            run.start()  # drive in the background; pull events meanwhile
            with run.stream.join() as events:
                async for event in events:
                    seen.append(event)
                    if isinstance(event, ModelResponse) and event.content == "done":
                        break
            reply = await run.result()

        assert reply.body == "done"
        assert [e for e in seen if isinstance(e, ToolCallEvent)] == [tool_call]

    async def test_result_returns_same_reply_after_start(self) -> None:
        agent = Agent("runner", config=TestConfig("hello"))

        async with agent.run("Hi!") as run:
            run.start()
            first = await run.result()
            second = await run.result()

        assert first is second
        assert first.body == "hello"

    async def test_start_is_idempotent(self) -> None:
        config = TrackingConfig(TestConfig("hello"))
        agent = Agent("runner", config=config)

        async with agent.run("Hi!") as run:
            run.start()
            run.start()  # second call is a no-op
            reply = await run.result()

        assert reply.body == "hello"
        assert len(config.calls) == 1

    async def test_leaving_after_model_response_cancels_queued_tools(self) -> None:
        started = []

        @tool
        async def write() -> None:
            started.append("write")

        agent = Agent("test", config=TestConfig(ToolCallEvent("write"), "done"), tools=[write])
        async with agent.run("run") as run, run.stream.get(ModelResponse) as response:
            run.start()
            assert (await response).tool_calls
        assert not started

    async def test_leaving_block_cancels_started_turn(self) -> None:
        gate = Gate()
        agent = Agent("runner", config=TestConfig(ToolCallEvent(name="pause"), "unreachable"), tools=[gate.pause])

        async with agent.run("Hi!") as run:
            run.start()
            await gate.wait_until_running(timeout=1.0)
            # leave the block without awaiting result()

        assert gate.cancelled, "leaving the block must cancel a started, still-running turn"

    async def test_start_outside_block_raises(self) -> None:
        agent = Agent("runner", config=TestConfig("hello"))
        run = agent.run("Hi!")

        with pytest.raises(RuntimeError, match="outside"):
            run.start()


@pytest.mark.asyncio
class TestRunScope:
    async def test_events_are_observable_on_stream_while_driving(self) -> None:
        tool_call = ToolCallEvent(name="ping", arguments="{}")
        agent = Agent(
            "runner",
            config=TestConfig(tool_call, "done"),
            tools=[tool(lambda: "pong", name="ping")],
        )

        seen: list[BaseEvent] = []

        async def capture(event: BaseEvent) -> None:
            seen.append(event)

        stream = MemoryStream()
        async with agent.run("Hi!", stream=stream) as run:
            assert run.stream is stream
            run.stream.subscribe(capture)
            result = await run.result()

            assert [e for e in seen if isinstance(e, ToolCallEvent)] == [tool_call]
            assert result.response in seen
            assert result.body == "done"

    async def test_turn_runs_on_result_not_on_enter(self) -> None:
        config = TrackingConfig(TestConfig(ModelResponse(ModelMessage("hi"))))
        agent = Agent("runner", config=config)

        async with agent.run("Hi!") as run:
            await asyncio.sleep(0)  # Give any eagerly scheduled driver a turn.
            assert config.calls == []
            result = await run.result()

        assert len(config.calls) == 1
        assert result.body == "hi"

    async def test_turn_never_runs_without_result(self) -> None:
        config = TrackingConfig(TestConfig("unused"))
        agent = Agent("runner", config=config)

        async with agent.run("Hi!"):
            await asyncio.sleep(0)

        assert config.calls == []
