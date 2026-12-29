# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from dataclasses import dataclass, field

import pytest
from dirty_equals import IsPartialDict

from ag2 import Agent, Context, MemoryStream, Scope, ScopedValue, observer
from ag2.compact import CompactTrigger, TailWindowCompact
from ag2.events import (
    BaseEvent,
    ChildEvent,
    DeliveryFailed,
    DownEvent,
    HaltEvent,
    HumanInputRequest,
    HumanMessage,
    ModelMessage,
    ModelMessageChunk,
    ModelResponse,
    TaskCancelled,
    TaskCompleted,
    TaskStarted,
    ToolCallEvent,
    ToolResultEvent,
    Usage,
    UsageEvent,
)
from ag2.knowledge import KnowledgePlugin, MemoryKnowledgeStore
from ag2.testing import Gate, TestConfig, TrackingConfig
from ag2.tools.subagents import DeliveryError, StreamHandle, background_agent_tool
from ag2.tools.subagents.run_task import run_task
from ag2.usage import UsageReport


@dataclass
class Journal:
    events: list[BaseEvent] = field(default_factory=list)

    async def record(self, event: BaseEvent) -> None:
        self.events.append(event)


@pytest.mark.asyncio
async def test_root_observes_original_leaf_and_counts_each_call_once() -> None:
    leaf = Agent(
        "leaf",
        config=TestConfig(
            ModelMessageChunk("working"),
            ModelResponse(ModelMessage("leaf done"), usage=Usage(total_tokens=30), model="leaf-model"),
        ),
    )
    worker = Agent(
        "worker",
        config=TestConfig(
            ToolCallEvent(name="task_leaf", arguments='{"objective": "dig"}'),
            ModelResponse(ModelMessage("worker done"), usage=Usage(total_tokens=20), model="worker-model"),
        ),
        tools=[leaf.as_tool(description="Dig")],
    )
    root = Agent(
        "root",
        config=TestConfig(
            ToolCallEvent(name="task_worker", arguments='{"objective": "organize"}'),
            ModelResponse(ModelMessage("root done"), usage=Usage(total_tokens=10), model="root-model"),
        ),
        tools=[worker.as_tool(description="Organize")],
    )
    journal = Journal()
    reply = await root.ask("start", stream=MemoryStream(), observers=[observer(callback=journal.record)])

    chunks = [e for e in journal.events if isinstance(e, ChildEvent) and isinstance(e.inner, ModelMessageChunk)]
    [chunk] = chunks
    assert chunk.inner == ModelMessageChunk("working")
    assert chunk.agent_name == chunk.origin.agent_name == "leaf"
    assert len(chunk.path) == 2
    assert chunk.path == chunk.origin.path
    history = list(await reply.history.get_events())
    assert not any(isinstance(e, ChildEvent) and isinstance(e.inner, ModelMessageChunk) for e in history)
    assert not any(isinstance(e, UsageEvent) and e.kind == "subtask" for e in history)
    report = await reply.usage()
    assert report.total.total_tokens == 60
    assert {model: usage.total_tokens for model, usage in report.by_model.items()} == {
        "leaf-model": 30,
        "worker-model": 20,
        "root-model": 10,
    }


class WorkSignal(BaseEvent):
    __conversational__ = False


class Directive(BaseEvent):
    __conversational__ = False
    text: str


@dataclass
class Guidance:
    origins: list[StreamHandle] = field(default_factory=list)

    async def monitor(self, event: BaseEvent) -> None:
        if isinstance(event, ChildEvent) and isinstance(event.inner, WorkSignal):
            self.origins.append(event.origin)
            await event.origin.send(Directive(text="keep digging"))

    async def receive(self, event: BaseEvent, ctx: Context) -> None:
        if isinstance(event, Directive):
            ctx.variables["guidance"] = event.text


async def seek_guidance(ctx: Context) -> str:
    """Receive guidance during this tool's execution."""
    await ctx.send(WorkSignal())
    guidance = ctx.variables["guidance"]
    assert isinstance(guidance, str)
    return guidance


@pytest.mark.asyncio
async def test_origin_addresses_the_leaf_without_echo_and_expires_after_completion() -> None:
    guidance, journal = Guidance(), Journal()
    request = ToolCallEvent("seek_guidance")
    config = TrackingConfig(TestConfig(request, "done"))
    leaf = Agent(
        "leaf",
        config=config,
        tools=[seek_guidance],
        observers=[observer(callback=guidance.receive)],
    )
    worker = Agent(
        "worker",
        config=TestConfig(ToolCallEvent(name="task_leaf", arguments='{"objective":"dig"}'), "done"),
        tools=[leaf.as_tool(description="Dig")],
    )
    root = Agent(
        "root",
        config=TestConfig(ToolCallEvent(name="task_worker", arguments='{"objective":"organize"}'), "done"),
        tools=[worker.as_tool(description="Organize")],
    )
    stream = MemoryStream()
    stream.subscribe(journal.record)
    await root.ask("start", stream=stream, observers=[observer(callback=guidance.monitor)])
    [origin] = guidance.origins
    assert origin.agent_name == "leaf"
    assert ToolResultEvent.from_call(request, "keep digging") in config.calls[-1].messages
    assert not any(isinstance(e, ChildEvent) and isinstance(e.inner, Directive) for e in journal.events)
    with pytest.raises(DeliveryError):
        await origin.send(Directive(text="too late"))
    [failure] = [e for e in journal.events if isinstance(e, DeliveryFailed)]
    assert failure.task_id == origin.task_id


async def long_work(ctx: Context) -> str:
    """A cancellable operation that must finish cleanup before its terminal."""
    try:
        await ctx.send(WorkSignal())
        await ctx.dependencies["work_gate"].pause()
    finally:
        ctx.variables["cleanup"].append("cleaned")
    return "unreachable"


async def stop_on_signal(event: BaseEvent, ctx: Context) -> None:
    if isinstance(event, ChildEvent) and isinstance(event.inner, WorkSignal):
        sibling = ctx.dependencies["sibling_gate"]
        await sibling.wait_until_running()
        try:
            await event.origin.send(HaltEvent(reason="budget", source="test"))
        finally:
            sibling.release()


@pytest.mark.asyncio
@pytest.mark.parametrize("same_name", [False, True])
async def test_targeted_halt_cancels_running_tool_without_aborting_parent_or_sibling(same_name: bool) -> None:
    child = Agent(
        "worker" if same_name else "child",
        config=TestConfig(ToolCallEvent(name="long_work", arguments="{}")),
        tools=[long_work],
    )
    probe = GuidanceProbe()
    sibling = Agent(
        "worker" if same_name else "sibling",
        config=TestConfig(ToolCallEvent(name="run", arguments="{}"), "sibling done"),
        tools=[probe.run],
    )
    root = Agent(
        "root",
        config=TestConfig(
            [
                ToolCallEvent(name="cancel_work", arguments='{"objective":"work"}'),
                ToolCallEvent(name="keep_work", arguments='{"objective":"work"}'),
            ],
            "root survived",
        ),
        tools=[
            child.as_tool(description="Work", name="cancel_work"),
            sibling.as_tool(description="Work", name="keep_work"),
        ],
        dependencies={"sibling_gate": probe.gate, "work_gate": Gate()},
        variables={"cleanup": ScopedValue([], scope=Scope.SHARED)},
    )
    journal = Journal()
    reply = await asyncio.wait_for(
        root.ask("start", observers=[observer(callback=stop_on_signal), observer(callback=journal.record)]), 2
    )
    assert reply.body == "root survived"
    assert probe.received == [False]
    assert reply.context.variables["cleanup"] == ["cleaned"]
    [cancelled] = [e for e in journal.events if isinstance(e, TaskCancelled)]
    [completed] = [e for e in journal.events if isinstance(e, TaskCompleted)]
    assert (cancelled.agent_name, cancelled.reason) == (child.name, "budget")
    assert completed.result == "sibling done"
    assert completed.task_id != cancelled.task_id


async def ask_human(ctx: Context) -> str:
    """Ask the owner of the human-input channel."""
    return await ctx.input("May I continue?", timeout=1)


def human_answer(event: HumanInputRequest) -> str:
    return "yes"


@pytest.mark.asyncio
@pytest.mark.parametrize("own_hook", [False, True])
async def test_root_audits_one_question_and_answer_from_leaf_with_either_hook_owner(own_hook: bool) -> None:
    leaf = Agent(
        "leaf",
        config=TestConfig(ToolCallEvent(name="ask_human", arguments="{}"), "done"),
        tools=[ask_human],
        hitl_hook=human_answer if own_hook else None,
    )
    worker = Agent(
        "worker",
        config=TestConfig(ToolCallEvent(name="task_leaf", arguments='{"objective":"ask"}'), "done"),
        tools=[leaf.as_tool(description="Ask")],
    )
    root = Agent(
        "root",
        config=TestConfig(ToolCallEvent(name="task_worker", arguments='{"objective":"ask"}'), "done"),
        tools=[worker.as_tool(description="Ask")],
        hitl_hook=human_answer,
    )
    journal = Journal()
    await root.ask("start", observers=[observer(callback=journal.record)])
    [(request_task, question)] = [
        (e.task_id, e.inner)
        for e in journal.events
        if isinstance(e, ChildEvent) and isinstance(e.inner, HumanInputRequest)
    ]
    [(answer_task, answer)] = [
        (e.task_id, e.inner) for e in journal.events if isinstance(e, ChildEvent) and isinstance(e.inner, HumanMessage)
    ]
    [leaf_task] = [e for e in journal.events if isinstance(e, TaskStarted) and e.agent_name == "leaf"]
    assert question.content == "May I continue?"
    assert (answer.parent_id, answer.content) == (question.id, "yes")
    assert request_task == answer_task == leaf_task.task_id


@dataclass
class GuidanceProbe:
    gate: Gate = field(default_factory=Gate)
    received: list[bool] = field(default_factory=list)

    async def run(self, ctx: Context) -> str:
        """Check whether guidance arrived while the tool was running."""
        await self.gate.pause()
        self.received.append("guidance" in ctx.variables)
        return "done"


@dataclass
class HaltCleanup:
    gate: Gate = field(default_factory=Gate)
    cleaned: asyncio.Event = field(default_factory=asyncio.Event)

    async def work(self) -> str:
        """Finish cleanup after an externally delivered Halt."""
        try:
            await self.gate.pause()
        finally:
            self.cleaned.set()
        return "unreachable"

    async def observe(self, event: BaseEvent) -> None:
        if isinstance(event, HaltEvent):
            await self.cleaned.wait()


@pytest.mark.asyncio
async def test_successfully_delivered_halt_remains_successful_during_recipient_cleanup() -> None:
    cleanup, journal = HaltCleanup(), Journal()
    ctx = Context(MemoryStream())
    ctx.stream.subscribe(journal.record)
    child = Agent(
        "child",
        config=TestConfig(ToolCallEvent(name="work", arguments="{}")),
        tools=[cleanup.work],
        observers=[observer(callback=cleanup.observe), observer(callback=journal.record)],
    )
    task = asyncio.create_task(run_task(child, "work", parent_context=ctx, task_id="child"))
    await cleanup.gate.wait_until_running()
    handle = next(event.origin for event in journal.events if isinstance(event, ChildEvent))
    await handle.send(HaltEvent(reason="stop", source="test"))
    result = await task
    assert result.cancelled
    assert cleanup.gate.cancelled
    assert cleanup.cleaned.is_set()
    assert not any(isinstance(event, DeliveryFailed) for event in await ctx.stream.history.get_events())


@pytest.mark.asyncio
async def test_queued_delegation_has_no_origin_and_does_not_capture_active_turn_delivery() -> None:
    probe = GuidanceProbe()
    guidance = Guidance()
    worker = Agent(
        "worker",
        config=TestConfig(ToolCallEvent(name="run", arguments="{}"), "done"),
        tools=[probe.run],
        observers=[observer(callback=guidance.receive)],
    )
    ctx = Context(MemoryStream())
    journal = Journal()
    ctx.stream.subscribe(journal.record)
    shared_stream = MemoryStream(storage=ctx.stream.history.storage)
    first = asyncio.create_task(run_task(worker, "first", parent_context=ctx, stream=shared_stream, task_id="first"))
    await probe.gate.wait_until_running()
    second = asyncio.create_task(run_task(worker, "second", parent_context=ctx, stream=shared_stream, task_id="second"))
    try:
        # Give the queued delegation a chance to contend for the active turn.
        await asyncio.sleep(0)
        observations = [event for event in journal.events if isinstance(event, ChildEvent)]
        assert {event.task_id for event in observations} == {"first"}
        await observations[0].origin.send(Directive(text="first only"))
    finally:
        probe.gate.release()
        results = await asyncio.gather(first, second)
    assert all(result.completed for result in results)
    assert probe.gate.peak == 1
    assert probe.received == [True, False]


@pytest.mark.asyncio
async def test_descendant_accounting_survives_compaction_and_serialized_replay() -> None:
    child = Agent(
        "child", config=TestConfig(ModelResponse(ModelMessage("done"), usage=Usage(total_tokens=30), model="child"))
    )
    root = Agent(
        "root",
        config=TestConfig(ToolCallEvent(name="task_child", arguments='{"objective":"work"}'), "done"),
        tools=[child.as_tool(description="Work")],
        plugins=[
            KnowledgePlugin(
                store=MemoryKnowledgeStore(),
                compact=TailWindowCompact(target=1),
                compact_trigger=CompactTrigger(max_events=1),
                expose_tool=False,
                write_event_log=False,
            )
        ],
    )
    reply = await root.ask("start")
    history = list(await reply.history.get_events())
    replayed = [type(event).from_dict(event.to_dict()) for event in history]
    assert UsageReport.from_events(replayed).total.total_tokens == 30
    assert UsageReport.from_events([*history, *replayed]).total.total_tokens == 30


@dataclass
class CancellationState:
    context: Context | None = None
    signals: int = 0

    async def record(self, event: BaseEvent, ctx: Context) -> None:
        inner = event.inner if isinstance(event, ChildEvent) else event
        if isinstance(inner, WorkSignal):
            self.context = ctx
            self.signals += 1


@pytest.mark.asyncio
async def test_parent_cancellation_settles_background_descendants_before_returning() -> None:
    gate = Gate()
    child = Agent("child", config=TestConfig(ToolCallEvent(name="long_work", arguments="{}")), tools=[long_work])
    root = Agent(
        "root",
        config=TestConfig([
            ToolCallEvent(name="background_task_child", arguments='{"objective":"work"}'),
            ToolCallEvent(name="long_work", arguments="{}"),
        ]),
        tools=[background_agent_tool(child, description="Work"), long_work],
        dependencies={"work_gate": gate},
        variables={"cleanup": ScopedValue([], scope=Scope.SHARED)},
    )
    state = CancellationState()
    turn = asyncio.create_task(root.ask("start", observers=[observer(callback=state.record)]))
    await gate.wait_until_running(2, timeout=2)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert gate.cancelled
    assert state.signals == 2
    assert state.context is not None
    assert state.context.variables["cleanup"] == ["cleaned", "cleaned"]


@pytest.mark.asyncio
async def test_republishing_a_usage_template_creates_distinct_source_publications() -> None:
    template = UsageEvent(Usage(total_tokens=10))
    child = Agent("child", config=TestConfig(template, "done"))
    root = Agent(
        "root",
        config=TestConfig(
            [
                ToolCallEvent(name="task_child", arguments='{"objective":"one"}'),
                ToolCallEvent(name="task_child", arguments='{"objective":"two"}'),
            ],
            "done",
        ),
        tools=[child.as_tool(description="Work")],
    )
    reply = await root.ask("start")
    assert (await reply.usage()).total.total_tokens == 20


@dataclass
class TurnRace:
    raw: bool = False
    first: Gate = field(default_factory=Gate)
    second: Gate = field(default_factory=Gate)

    async def hold(self, ctx: Context) -> str:
        """Hold each persistent turn at a public tool boundary."""
        gate = self.first if ctx.variables["number"] == 1 else self.second
        await gate.pause()
        return "done"

    async def advance_during_audit(self, event: BaseEvent) -> BaseEvent:
        if (self.raw and isinstance(event, HaltEvent)) or (
            not self.raw and isinstance(event, DownEvent) and event.task_id == "first"
        ):
            self.first.release()
            await self.second.wait_until_running()
        return event


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["sender", "recipient_audit", "recipient_event"])
async def test_downlink_revalidates_its_recipient_after_an_awaiting_audit(stage: str) -> None:
    race = TurnRace(raw=stage == "recipient_event")
    ctx = Context(MemoryStream(), variables={"number": 1})
    journal = Journal()
    ctx.stream.subscribe(journal.record)
    stream = MemoryStream(storage=ctx.stream.history.storage)
    if stage == "sender":
        ctx.stream.subscribe(race.advance_during_audit)
    else:
        stream.subscribe(race.advance_during_audit, interrupt=True)
    worker = Agent("worker", config=TestConfig(ToolCallEvent(name="hold", arguments="{}"), "done"), tools=[race.hold])
    first = asyncio.create_task(run_task(worker, "first", parent_context=ctx, stream=stream, task_id="first"))
    await race.first.wait_until_running()
    handle = next(
        event.origin for event in journal.events if isinstance(event, TaskStarted) and event.task_id == "first"
    )
    assert handle.task_id == "first"
    ctx.variables["number"] = 2
    second = asyncio.create_task(run_task(worker, "second", parent_context=ctx, stream=stream, task_id="second"))
    try:
        with pytest.raises(DeliveryError):
            await handle.send(HaltEvent(reason="stop first", source="test"))
        assert race.second.running == 1
    finally:
        race.first.release()
        race.second.release()
        results = await asyncio.gather(first, second)
    assert all(result.completed for result in results)


async def halt_on_spend(event: UsageEvent) -> None:
    await event.origin.send(HaltEvent(reason="budget spent", source="test"))


@pytest.mark.asyncio
@pytest.mark.parametrize("emit_events", [True, False])
async def test_usage_retained_at_source_when_upward_delivery_cancels_it(emit_events: bool) -> None:
    ctx = Context(MemoryStream())
    ctx.stream.where(UsageEvent).subscribe(halt_on_spend)
    child = Agent(
        "child", config=TestConfig(ModelResponse(ModelMessage("done"), usage=Usage(total_tokens=30), model="child"))
    )
    result = await run_task(child, "work", parent_context=ctx, emit_events=emit_events)
    assert result.cancelled
    assert result.usage == Usage(total_tokens=30)
    assert UsageReport.from_events(await result.stream.history.get_events()).total == Usage(total_tokens=30)
    assert UsageReport.from_events(await ctx.stream.history.get_events()).total == Usage(total_tokens=30)


@pytest.mark.asyncio
async def test_parent_cancellation_retains_usage_while_its_interrupter_is_awaiting(context: Context) -> None:
    gate = Gate()

    async def pause(event: UsageEvent) -> UsageEvent:
        await gate.pause()
        return event

    context.stream.where(UsageEvent).subscribe(pause, interrupt=True)
    stream = MemoryStream(history_source=context.stream.history)
    child = Agent("child", config=TestConfig(UsageEvent(Usage(total_tokens=30)), "done"))
    task = asyncio.create_task(run_task(child, "work", parent_context=context, stream=stream))
    await gate.wait_until_running()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert gate.cancelled
    assert UsageReport.from_events(await stream.history.get_events()).total == Usage(total_tokens=30)
    assert UsageReport.from_events(await context.stream.history.get_events()).total == Usage(total_tokens=30)


async def guide(event: ChildEvent) -> None:
    if isinstance(event.inner, WorkSignal):
        await event.origin.send(Directive(text="from middle"))


@pytest.mark.asyncio
async def test_nested_delivery_records_the_calling_ancestor_as_author() -> None:
    guidance = Guidance()
    leaf = Agent(
        "leaf",
        config=TestConfig(ToolCallEvent(name="seek_guidance", arguments="{}"), "done"),
        tools=[seek_guidance],
        observers=[observer(callback=guidance.receive)],
    )
    middle = Agent(
        "middle",
        config=TestConfig(ToolCallEvent(name="task_leaf", arguments='{"objective":"work"}'), "done"),
        tools=[leaf.as_tool(description="Work")],
        observers=[observer(ChildEvent, callback=guide)],
    )
    ctx = Context(MemoryStream())
    result = await run_task(middle, "organize", parent_context=ctx, task_id="middle")
    assert result.completed
    audits = [
        event.inner
        for event in await ctx.stream.history.get_events()
        if isinstance(event, ChildEvent) and isinstance(event.inner, DownEvent)
    ]
    assert len(audits) == 1
    assert audits[0].to_dict() == IsPartialDict({
        "origin_task_id": "middle",
        "origin_path": ["middle"],
        "origin_stream_id": str(result.stream.id),
    })
