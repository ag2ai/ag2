# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import Iterable
from typing import Annotated

import pytest

from ag2 import Agent, Context, Inject, MemoryStream, Scope, ScopedValue, ToolResult, Variable, tool
from ag2.context import StreamId
from ag2.events import (
    BaseEvent,
    HumanInputRequest,
    HumanMessage,
    MessageEnqueued,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TaskCompleted,
    TaskFailed,
    TaskStarted,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolResultEvent,
    ToolResultsEvent,
    Usage,
    UsageEvent,
)
from ag2.history import MemoryStorage
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.subagents import StreamOrFactory, background_agent_tool, subagent_tool
from ag2.tools.subagents.run_task import run_task
from ag2.tools.types import FunctionToolSchema
from ag2.usage import UsageReport


@pytest.mark.asyncio
class TestRunTask:
    async def test_basic(self, context: Context) -> None:
        worker = Agent("worker", config=TestConfig("Task done!"))

        result = await run_task(worker, "Do something", parent_context=context)

        assert result.completed and not result.cancelled
        assert result.error is None
        assert result.result == "Task done!"
        assert result.objective == "Do something"

    async def test_with_context(self, context: Context) -> None:
        config = TrackingConfig(TestConfig("Analyzed."))
        analyst = Agent("analyst", config=config)

        result = await run_task(analyst, "Analyze data", parent_context=context, context="Here is some data")

        assert result.completed
        [call] = config.calls
        assert call.input_texts == ("Analyze data\n\n## Context\nHere is some data",)

    async def test_failure(self, context: Context) -> None:
        worker = Agent("broken", config=TestConfig(ConnectionError("provider unavailable")))

        result = await run_task(worker, "This will fail", parent_context=context)

        assert not result.completed and not result.cancelled
        assert isinstance(result.error, ConnectionError)
        assert str(result.error) == "provider unavailable"
        assert result.result is None
        assert result.usage == Usage()
        assert UsageReport.from_events(await context.stream.history.get_events()).total == Usage()
        assert not await context.stream.history.where(TaskCompleted).all()

    @pytest.mark.parametrize("custom", [False, True])
    async def test_task_stream(self, context: Context, custom: bool) -> None:
        worker = Agent("worker", config=TestConfig("Done."))
        stream = MemoryStream() if custom else None

        result = await run_task(worker, "Do it", parent_context=context, stream=stream)

        assert result.completed
        if stream is None:
            assert isinstance(result.stream, MemoryStream)
            assert result.stream.history.storage is context.stream.history.storage
        else:
            assert result.stream is stream
        assert result.stream.id != context.stream.id
        assert await result.stream.history.where(ModelRequest).all() == [ModelRequest([TextInput("Do it")])]
        assert await result.stream.history.where(ModelResponse).all() == [ModelResponse(ModelMessage("Done."))]
        assert not await context.stream.history.where(ModelRequest).all()

    async def test_with_dependencies(self, context: Context) -> None:
        @tool
        def get_db_name(db_name: Annotated[str, Inject("db_name")]) -> str:
            """Get the database name."""
            return db_name

        call = ToolCallEvent("get_db_name")
        config = TrackingConfig(TestConfig(call, "Got it."))
        worker = Agent("worker", config=config, tools=[get_db_name])
        context.dependencies["db_name"] = "prod_db"

        result = await run_task(worker, "Check DB", parent_context=context)

        assert result.completed
        assert ToolResultEvent.from_call(call, "prod_db") in config.calls[-1].messages


@pytest.mark.asyncio
class TestSpecialistDelegation:
    @pytest.mark.parametrize("via_method", [True, False], ids=["as_tool", "subagent_tool"])
    async def test_delegation_returns_the_specialist_answer(self, via_method: bool) -> None:
        research = TrackingConfig(TestConfig("Research findings: X is true."))
        researcher = Agent("researcher", config=research)
        delegate = (
            researcher.as_tool(description="Research")
            if via_method
            else subagent_tool(researcher, description="Research")
        )
        call = ToolCallEvent("task_researcher", arguments='{"objective": "Find info about X"}')
        config = TrackingConfig(TestConfig(call, "Based on research, X is true."))
        coordinator = Agent("coordinator", config=config, tools=[delegate])

        reply = await coordinator.ask("Tell me about X")

        assert reply.body == "Based on research, X is true."
        [request] = research.calls
        assert request.input_texts == ("Find info about X",)
        expected = ToolResult(
            "Research findings: X is true.",
            metadata={"ag2.subagent.name": "researcher", "ag2.subagent.status": "completed"},
        )
        assert ToolResultsEvent([ToolResultEvent.from_call(call, expected)]) in config.calls[-1].messages

    async def test_with_context_param(self) -> None:
        config = TrackingConfig(TestConfig("Found data."))
        researcher = Agent("researcher", config=config)
        coordinator = Agent(
            "coordinator",
            config=TestConfig(
                ToolCallEvent(
                    "task_researcher", arguments='{"objective": "Find X", "context": "Focus on recent papers"}'
                ),
                "Done.",
            ),
            tools=[researcher.as_tool(description="Research")],
        )

        reply = await coordinator.ask("Research X")

        [call] = config.calls
        assert call.input_texts == ("Find X\n\n## Context\nFocus on recent papers",)
        [completed] = await reply.history.where(TaskCompleted).all()
        assert completed.result == "Found data."

    async def test_with_tools(self) -> None:
        @tool
        def lookup(term: str) -> str:
            """Look up a term."""
            return f"Definition of {term}: something important"

        lookup_call = ToolCallEvent("lookup", arguments='{"term": "quantum"}')
        research = TrackingConfig(TestConfig(lookup_call, "Quantum means something important."))
        researcher = Agent("researcher", config=research, tools=[lookup])
        delegate = ToolCallEvent("task_researcher", arguments='{"objective": "Define quantum"}')
        config = TrackingConfig(TestConfig(delegate, "Quantum is important."))
        coordinator = Agent(
            "coordinator", config=config, tools=[researcher.as_tool(description="Research with lookup")]
        )

        reply = await coordinator.ask("What is quantum?")

        assert reply.body == "Quantum is important."
        assert (
            ToolResultEvent.from_call(lookup_call, "Definition of quantum: something important")
            in research.calls[-1].messages
        )
        expected = ToolResult(
            "Quantum means something important.",
            metadata={"ag2.subagent.name": "researcher", "ag2.subagent.status": "completed"},
        )
        assert ToolResultEvent.from_call(delegate, expected) in config.calls[-1].messages
        assert lookup_call not in config.calls[-1].messages
        [completed] = await reply.history.where(TaskCompleted).all()
        history = await reply.history.storage.get_history(completed.task_stream)
        assert [event for event in history if isinstance(event, ToolCallEvent)] == [lookup_call]

    async def test_multiple_specialists(self) -> None:
        researcher = Agent("researcher", config=TestConfig("Research done."))
        writing = TrackingConfig(TestConfig("Article written."))
        writer = Agent("writer", config=writing)
        coordinator = Agent(
            "coordinator",
            config=TestConfig(
                ToolCallEvent("task_researcher", arguments='{"objective": "Research topic"}'),
                ToolCallEvent("task_writer", arguments='{"objective": "Write article", "context": "Research done."}'),
                "All done.",
            ),
            tools=[researcher.as_tool(description="Research"), writer.as_tool(description="Write")],
        )

        reply = await coordinator.ask("Write a report")

        assert reply.body == "All done."
        assert writing.calls[0].input_texts == ("Write article\n\n## Context\nResearch done.",)
        events = await reply.history.where(TaskStarted | TaskCompleted).all()
        assert [(type(e), e.agent_name) for e in events if isinstance(e, (TaskStarted, TaskCompleted))] == [
            (TaskStarted, "researcher"),
            (TaskCompleted, "researcher"),
            (TaskStarted, "writer"),
            (TaskCompleted, "writer"),
        ]

    async def test_self_delegation(self) -> None:
        inner = Agent("analyst", config=TestConfig("Sub-task A done."))
        call = ToolCallEvent("self_delegate", arguments='{"objective": "Sub-task A"}')
        config = TrackingConfig(TestConfig(call, "All sub-tasks complete."))
        agent = Agent("analyst", config=config)
        agent.add_tool(inner.as_tool(description="Break work into sub-tasks", name="self_delegate"))

        reply = await agent.ask("Do complex analysis")

        assert reply.body == "All sub-tasks complete."
        expected = ToolResult(
            "Sub-task A done.", metadata={"ag2.subagent.name": "analyst", "ag2.subagent.status": "completed"}
        )
        assert ToolResultEvent.from_call(call, expected) in config.calls[-1].messages


@pytest.mark.asyncio
class TestLifecycleEvents:
    async def test_on_parent_stream(self) -> None:
        researcher = Agent("researcher", config=TestConfig("Found it."))
        call = ToolCallEvent("task_researcher", arguments='{"objective": "Search for Y"}')
        coordinator = Agent(
            "coordinator", config=TestConfig(call, "Done."), tools=[researcher.as_tool(description="Research agent")]
        )
        stream = MemoryStream()

        await coordinator.ask("Find Y", stream=stream)

        [started] = await stream.history.where(TaskStarted).all()
        [completed] = await stream.history.where(TaskCompleted).all()
        assert started.parent_tool_call_id == call.id
        assert started.task_id == completed.task_id
        assert started.agent_name == completed.agent_name == "researcher"
        assert started.objective == completed.objective == "Search for Y"
        assert completed.result == "Found it."
        assert not await stream.history.where(TaskFailed).all()

    async def test_completed_has_stream_reference(self) -> None:
        worker = Agent("worker", config=TestConfig("Done."))
        coordinator = Agent(
            "coordinator",
            config=TestConfig(ToolCallEvent("task_worker", arguments='{"objective": "Do work"}'), "OK."),
            tools=[worker.as_tool(description="Worker")],
        )

        reply = await coordinator.ask("Go")

        [completed] = await reply.history.where(TaskCompleted).all()
        assert completed.task_stream != reply.context.stream.id
        events = await reply.history.storage.get_history(completed.task_stream)
        assert [e for e in events if isinstance(e, (ModelRequest, ModelResponse))] == [
            ModelRequest([TextInput("Do work")]),
            ModelResponse(ModelMessage("Done.")),
        ]

    async def test_failure_event(self) -> None:
        broken = Agent("broken", config=TestConfig(RuntimeError("provider failed")))
        call = ToolCallEvent("task_broken", arguments='{"objective": "Do impossible thing"}')
        config = TrackingConfig(TestConfig(call, "It failed."))
        coordinator = Agent("coordinator", config=config, tools=[broken.as_tool(description="Broken agent")])

        reply = await coordinator.ask("Try impossible")

        [started] = await reply.history.where(TaskStarted).all()
        [failed] = await reply.history.where(TaskFailed).all()
        assert failed.task_id == started.task_id
        assert failed.agent_name == "broken"
        assert failed.objective == "Do impossible thing"
        assert isinstance(failed.error, RuntimeError)
        assert "RuntimeError: provider failed" in failed.content
        assert not await reply.history.where(TaskCompleted).all()
        expected = ToolResult(
            "Sub-task 'broken' failed: provider failed",
            metadata={"ag2.subagent.name": "broken", "ag2.subagent.status": "failed"},
        )
        assert ToolResultEvent.from_call(call, expected) in config.calls[-1].messages


@pytest.mark.asyncio
class TestVariablesPropagation:
    async def test_propagates_variables(self) -> None:
        @tool
        def read_var(secret: Annotated[str, Variable("secret")]) -> str:
            """Read a variable from context."""
            return secret

        call = ToolCallEvent("read_var")
        config = TrackingConfig(TestConfig(call, "Got the secret."))
        worker = Agent("worker", config=config, tools=[read_var])
        coordinator = Agent(
            "coordinator",
            config=TestConfig(ToolCallEvent("task_worker", arguments='{"objective": "Read the secret"}'), "Done."),
            tools=[worker.as_tool(description="Worker with variable access")],
        )

        await coordinator.ask("Get secret", variables={"secret": "42"})

        [before, after] = config.calls
        assert before.variables["secret"] == "42"
        assert ToolResultEvent.from_call(call, "42") in after.messages

    async def test_child_mutations_do_not_leak_to_parent(self) -> None:
        @tool
        def mutate_var(ctx: Context) -> str:
            ctx.variables["new_key"] = "new_value"
            ctx.variables["counter"] += 1
            ctx.variables["items"].append("child")
            return "mutated"

        config = TrackingConfig(TestConfig(ToolCallEvent("mutate_var"), "Done."))
        worker = Agent("worker", config=config, tools=[mutate_var])
        coordinator = Agent(
            "coordinator",
            config=TestConfig(ToolCallEvent("task_worker", arguments='{"objective":"Mutate"}'), "Done."),
            tools=[worker.as_tool(description="Update the worker's copy")],
        )

        reply = await coordinator.ask(
            "Delegate", variables={"counter": 10, "items": ["root"], "private": ScopedValue("local", Scope.LOCAL)}
        )

        before, after = config.calls
        assert "private" not in before.variables
        assert after.variables == {"counter": 11, "items": ["root", "child"], "new_key": "new_value"}
        assert dict(reply.context.variables) == {"counter": 10, "items": ["root"], "private": "local"}


class BreakableStorage(MemoryStorage):
    """Writes continue after the history backend goes offline."""

    broken = False

    async def get_history(self, stream_id: StreamId) -> Iterable[BaseEvent]:
        if self.broken:
            raise ConnectionError("storage backend is down")
        return await super().get_history(stream_id)


@pytest.mark.asyncio
class TestSubtaskSourceUsage:
    async def test_each_source_call_keeps_its_provider_and_model(self, context: Context) -> None:
        @tool
        def noop() -> str:
            """A tool that does nothing."""
            return "ok"

        first = Usage(prompt_tokens=10, completion_tokens=5)
        second = Usage(prompt_tokens=20, completion_tokens=8)
        worker = Agent(
            "worker",
            config=TestConfig(
                ModelResponse(
                    tool_calls=ToolCallsEvent([ToolCallEvent("noop")]), usage=first, model="small", provider="first"
                ),
                ModelResponse(ModelMessage("done"), usage=second, model="large", provider="second"),
            ),
            tools=[noop],
        )

        result = await run_task(worker, "work", parent_context=context)

        report = UsageReport.from_events(await context.stream.history.get_events())
        assert result.completed
        assert report.total == result.usage == Usage(prompt_tokens=30, completion_tokens=13)
        assert report.by_model == {"small": first, "large": second}
        assert report.by_provider == {"first": first, "second": second}
        assert [record.kind for record in report.records] == ["model_call", "model_call"]

    async def test_failure_keeps_previously_published_spend(self, context: Context) -> None:
        @tool
        def flaky() -> str:
            """A downstream API that fails."""
            raise RuntimeError("downstream API is down")

        spent = Usage(prompt_tokens=250, completion_tokens=50, total_tokens=300)
        worker = Agent(
            "worker",
            config=TestConfig(ModelResponse(tool_calls=ToolCallsEvent([ToolCallEvent("flaky")]), usage=spent)),
            tools=[flaky],
        )

        result = await run_task(worker, "work", parent_context=context)

        assert not result.completed
        assert isinstance(result.error, RuntimeError)
        assert str(result.error) == "downstream API is down"
        events = list(await context.stream.history.get_events())
        assert UsageReport.from_events(events).total == result.usage == spent
        assert [type(event) for event in events if isinstance(event, (UsageEvent, TaskFailed, TaskCompleted))] == [
            UsageEvent,
            TaskFailed,
        ]

    async def test_lifecycle_suppression_does_not_suppress_accounting(self, context: Context) -> None:
        spent = Usage(total_tokens=30)
        worker = Agent("worker", config=TestConfig(ModelResponse(ModelMessage("done"), usage=spent)))

        result = await run_task(worker, "work", parent_context=context, emit_events=False)

        events = list(await context.stream.history.get_events())
        assert result.completed
        assert UsageReport.from_events(events).total == spent
        assert not any(isinstance(event.source_event, (TaskStarted, TaskCompleted, TaskFailed)) for event in events)

    async def test_storage_outage_does_not_hide_spend_or_failure(self, context: Context) -> None:
        storage = BreakableStorage()

        @tool
        async def break_storage() -> str:
            """Simulate a storage outage during a tool failure."""
            storage.broken = True
            raise RuntimeError("downstream API is down")

        spent = Usage(total_tokens=30)
        worker = Agent(
            "worker",
            config=TestConfig(ModelResponse(tool_calls=ToolCallsEvent([ToolCallEvent("break_storage")]), usage=spent)),
            tools=[break_storage],
        )

        result = await run_task(worker, "work", parent_context=context, stream=MemoryStream(storage=storage))

        assert not result.completed
        assert isinstance(result.error, ConnectionError)
        assert str(result.error) == "storage backend is down"
        assert UsageReport.from_events(await context.stream.history.get_events()).total == result.usage == spent


@pytest.mark.asyncio
@pytest.mark.parametrize("own_hook", [False, True], ids=["use-parent", "prefer-worker"])
async def test_hitl_propagation(own_hook: bool) -> None:
    heard: list[tuple[str, HumanInputRequest]] = []

    def parent_hitl(event: HumanInputRequest) -> HumanMessage:
        heard.append(("parent", event))
        return HumanMessage("parent answer")

    def worker_hitl(event: HumanInputRequest) -> HumanMessage:
        heard.append(("worker", event))
        return HumanMessage("worker answer")

    call = ToolCallEvent("ask_human")
    config = TrackingConfig(TestConfig(call, "Done."))
    worker = Agent("worker", config=config)
    if own_hook:
        worker.hitl_hook(worker_hitl)

    @worker.tool
    async def ask_human(ctx: Context) -> str:
        """Ask for human input."""
        return await ctx.input("Need approval", timeout=1.0)

    coordinator = Agent(
        "coordinator",
        config=TestConfig(ToolCallEvent("task_worker", arguments='{"objective": "Get approval"}'), "OK."),
        tools=[worker.as_tool(description="Worker")],
        hitl_hook=parent_hitl,
    )

    reply = await coordinator.ask("Go")

    [(owner, request)] = heard
    assert owner == ("worker" if own_hook else "parent")
    assert request.content == "Need approval"
    if not own_hook:
        [task] = await reply.history.where(TaskStarted).all()
        assert request.task_id == task.task_id
    assert ToolResultEvent.from_call(call, f"{owner} answer") in config.calls[-1].messages


class WorkerStream(MemoryStream):
    """A stream whose constructor also matches the stream factory signature."""

    def __init__(self, agent: Agent, context: Context) -> None:
        super().__init__(history_source=context.stream.history)


class WorkerSession:
    """A factory class that exposes the stream operations on its instances only."""

    def __init__(self, agent: Agent, context: Context) -> None:
        stream = WorkerStream(agent, context)
        self.id = stream.id
        self.history = stream.history
        self.pending_messages = stream.pending_messages
        self.send = stream.send
        self.enqueue = stream.enqueue
        self.spawn_background = stream.spawn_background
        self.where = stream.where
        self.join = stream.join
        self.subscribe = stream.subscribe
        self.unsubscribe = stream.unsubscribe
        self.sub_scope = stream.sub_scope
        self.get = stream.get


@pytest.mark.parametrize("background", [False, True])
def test_stream_class_is_not_a_stream_instance(background: bool) -> None:
    worker = Agent("worker", config=TestConfig("done"))

    with pytest.raises(TypeError, match="not an instance"):
        if background:
            background_agent_tool(worker, description="Work", stream=WorkerStream)
        else:
            worker.as_tool(description="Work", stream=WorkerStream)


@pytest.mark.asyncio
class TestAsToolStreamArgument:
    @pytest.mark.parametrize("background", [False, True], ids=["foreground", "background"])
    @pytest.mark.parametrize("invalid_stream", [42, "not a stream"])
    async def test_invalid_injected_stream_fails_at_registration(
        self, context: Context, background: bool, invalid_stream: int | str
    ) -> None:
        """A per-request stream can be misconfigured before a worker ever runs."""
        worker = Agent("worker", config=TestConfig("done"))
        config = TrackingConfig(TestConfig("ready"))
        coordinator = Agent("coordinator", config=config)

        @tool
        def register_worker(stream: Annotated[StreamOrFactory, Inject("worker_stream")]) -> str:
            """Attach the worker with the stream supplied by this request."""
            delegate = (
                background_agent_tool(worker, description="Work", stream=stream)
                if background
                else worker.as_tool(description="Work", stream=stream)
            )
            coordinator.add_tool(delegate)
            return delegate.name

        context.dependencies["worker_stream"] = invalid_stream
        failure = await register_worker(ToolCallEvent("register_worker"), context)

        assert isinstance(failure, ToolErrorEvent)
        assert isinstance(failure.error, TypeError)
        assert "must be a Stream instance" in str(failure.error)
        await coordinator.ask("Which workers are available?")
        assert config.calls[0].tools == ()

        context.dependencies["worker_stream"] = MemoryStream()
        retry = ToolCallEvent("register_worker")
        name = "background_task_worker" if background else "task_worker"
        assert await register_worker(retry, context) == ToolResultEvent.from_call(retry, name)
        await coordinator.ask("Which workers are available?")
        [registered] = config.calls[-1].tools
        assert isinstance(registered, FunctionToolSchema)
        assert registered.function.name == name

    @pytest.mark.parametrize("mode", ["default", "instance", "factory", "factory_class"])
    async def test_history_across_delegations(self, mode: str) -> None:
        config = TrackingConfig(TestConfig("A done.", "B done.", persistent=True))
        worker = Agent("worker", config=config)
        streams: list[MemoryStream] = []

        def make_stream(agent: Agent, context: Context) -> MemoryStream:
            stream = WorkerStream(agent, context)
            streams.append(stream)
            return stream

        stream: StreamOrFactory | None = None
        if mode == "instance":
            stream = MemoryStream()
            streams.append(stream)
        elif mode == "factory":
            stream = make_stream
        elif mode == "factory_class":
            stream = WorkerSession
        coordinator = Agent(
            "coordinator",
            config=TestConfig(
                ToolCallEvent("task_worker", arguments='{"objective": "Task A"}'),
                ToolCallEvent("task_worker", arguments='{"objective": "Task B"}'),
                "Both done.",
            ),
            tools=[worker.as_tool(description="Worker", stream=stream)],
        )

        reply = await coordinator.ask("Do A and B")

        first, second = config.calls
        request_a = ModelRequest([TextInput("Task A")])
        request_b = ModelRequest([TextInput("Task B")])
        assert first.messages == (request_a,)
        a, b = await reply.history.where(TaskCompleted).all()
        assert (a.result, b.result) == ("A done.", "B done.")
        if mode == "instance":
            [shared] = streams
            assert a.task_stream == b.task_stream == shared.id
            assert second.messages == (request_a, ModelResponse(ModelMessage("A done.")), request_b)
            assert await shared.history.where(ModelRequest).all() == [request_a, request_b]
        else:
            assert a.task_stream != b.task_stream
            assert second.messages == (request_b,)
            if mode == "factory":
                assert [s.id for s in streams] == [a.task_stream, b.task_stream]
                assert [await s.history.where(ModelRequest).all() for s in streams] == [[request_a], [request_b]]

    @pytest.mark.parametrize("background", [False, True], ids=["foreground", "background"])
    @pytest.mark.parametrize("mode", ["default", "instance", "factory"])
    async def test_stream_captures_subagent_events(self, mode: str, background: bool) -> None:
        worker = Agent("worker", config=TestConfig("Found X."))
        parent = MemoryStream()
        child = MemoryStream()

        def factory(agent: Agent, context: Context) -> MemoryStream:
            assert agent is worker
            assert context.stream is parent
            return child

        stream: StreamOrFactory | None = None
        if mode == "instance":
            stream = child
        elif mode == "factory":
            stream = factory
        delegate = (
            background_agent_tool(worker, description="Research", stream=stream)
            if background
            else worker.as_tool(description="Research", stream=stream)
        )
        name = "background_task_worker" if background else "task_worker"
        coordinator = Agent(
            "coordinator",
            config=TestConfig(ToolCallEvent(name, arguments='{"objective": "Find X"}'), "OK."),
            tools=[delegate],
        )

        if background:
            async with asyncio.timeout(5), parent.get(MessageEnqueued) as enqueued:
                await coordinator.ask("Go", stream=parent)
                await enqueued
        else:
            await coordinator.ask("Go", stream=parent)

        [completed] = await parent.history.where(TaskCompleted).all()
        assert completed.result == "Found X."
        if mode == "default":
            assert completed.task_stream != parent.id
            events = await parent.history.storage.get_history(completed.task_stream)
        else:
            assert completed.task_stream == child.id
            events = await child.history.get_events()
        assert [event for event in events if isinstance(event, (ModelRequest, ModelResponse))] == [
            ModelRequest([TextInput("Find X")]),
            ModelResponse(ModelMessage("Found X.")),
        ]
