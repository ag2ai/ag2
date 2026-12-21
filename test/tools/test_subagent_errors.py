# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Delegation outcomes as seen by the parent model and by evaluation (#3825, #3009)."""

import asyncio
from importlib.util import find_spec

import pytest
from dirty_equals import IsPartialDict

from ag2 import Agent, Context, MemoryStream, Toolkit, observer, tool
from ag2.eval import InMemoryTraceSource, Trace, TraceRef, evaluate_traces, run_agent
from ag2.eval.scorers import agent_judge, failure_attribution, no_subagent_failures, no_tool_errors
from ag2.events import (
    BaseEvent,
    ChildEvent,
    HaltEvent,
    ModelMessageChunk,
    ModelRequest,
    ModelResponse,
    TaskCancelled,
    TaskCompleted,
    TaskExpired,
    TaskFailed,
    TaskStarted,
    TextInput,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResult,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.middleware import AgentTurn, BaseMiddleware, ToolExecution, ToolResultType
from ag2.observers import Observer
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.subagents import subagent_tool
from test._helpers import single_text_input


@observer(TaskStarted)
async def stop_worker(event: TaskStarted) -> None:
    await event.origin.send(HaltEvent(reason="budget exceeded", source="test"))


@observer(ChildEvent)
async def stop_on_request(event: ChildEvent) -> None:
    if isinstance(event.source_event, ModelRequest):
        await event.origin.send(HaltEvent(reason="budget exceeded", source="test"))


@observer(ChildEvent)
async def stop_on_chunk(event: ChildEvent, ctx: Context) -> None:
    if isinstance(event.source_event, ModelMessageChunk):
        await event.origin.send(HaltEvent(reason="budget exceeded", source="test"))
        if ctx.dependencies.get("raise_after_halt"):
            raise RuntimeError("observer failed")


async def settle_early(event: TaskStarted, ctx: Context) -> None:
    terminal: TaskFailed | TaskCancelled | TaskExpired
    match ctx.dependencies["terminal"]:
        case "failed":
            terminal = TaskFailed(
                task_id=event.task_id,
                agent_name=event.agent_name,
                objective=event.objective,
                error=RuntimeError("early"),
            )
        case "cancelled":
            terminal = TaskCancelled(
                task_id=event.task_id, agent_name=event.agent_name, objective=event.objective, reason="stop"
            )
        case _:
            terminal = TaskExpired(task_id=event.task_id, agent_name=event.agent_name, objective=event.objective)
    await ctx.send(terminal)


def research() -> ToolCallEvent:
    return ToolCallEvent("custom_research", arguments='{"objective":"fetch pricing"}')


async def record_result(call_next: ToolExecution, event: ToolCallEvent, context: Context) -> ToolResultType:
    result = await call_next(event, context)
    context.dependencies["seen"].append(result)
    return result


async def wait_for_cancellation(ctx: Context) -> None:
    ctx.dependencies["started"].set()
    await asyncio.Event().wait()


class Resource(BaseMiddleware):
    async def on_turn(self, call_next: AgentTurn, event: BaseEvent, context: Context) -> ModelResponse:
        log = context.dependencies["log"]
        log.append("opened")
        try:
            return await call_next(event, context)
        finally:
            log.append("closing")
            await asyncio.sleep(0)
            log.append("closed")


@pytest.mark.asyncio
class TestParentDelegation:
    @pytest.mark.parametrize(
        ("status", "terminal", "text"),
        [
            ("failed", TaskFailed, "Sub-task 'worker' failed: provider outage"),
            ("cancelled", TaskCancelled, "Sub-task 'worker' cancelled: budget exceeded"),
            ("completed", TaskCompleted, "healthy"),
        ],
    )
    async def test_worker_outcome_is_a_readable_result(self, status: str, terminal: type, text: str) -> None:
        worker = Agent(
            "worker", config=TestConfig(RuntimeError("provider outage") if status == "failed" else "healthy")
        )
        delegate = subagent_tool(worker, description="Fetch data", name="custom_research")
        config = TrackingConfig(TestConfig(research(), "done"))
        parent = Agent("parent", config=config, tools=[Toolkit(delegate, middleware=[record_result])])
        seen: list[ToolResultType] = []

        reply = await parent.ask(
            "Go", observers=[stop_worker] if status == "cancelled" else [], dependencies={"seen": seen}
        )

        assert reply.body == "done"
        history = list(await reply.history.get_events())
        assert any(isinstance(event, terminal) for event in history)
        assert not any(isinstance(event, ToolErrorEvent) for event in history)
        _, second = config.calls
        results = second.messages[-1]
        assert isinstance(results, ToolResultsEvent)
        [result] = results.results
        assert seen == [result]
        assert type(result) is ToolResultEvent
        assert result.name == "custom_research"
        assert result.result.parts == [TextInput(text)]
        assert result.result.metadata == {"ag2.subagent.name": "worker", "ag2.subagent.status": status}

    @pytest.mark.parametrize("stop", [stop_worker, stop_on_request], ids=["start", "request"])
    async def test_halt_before_call_precedes_an_immediate_model_error(self, stop: Observer) -> None:
        config = TrackingConfig(TestConfig(RuntimeError("outage")))
        worker = Agent("worker", config=config)
        parent = Agent(
            "parent",
            config=TestConfig(research(), "stopped"),
            tools=[worker.as_tool(description="Research", name="custom_research")],
            observers=[stop],
        )
        reply = await parent.ask("Go")
        history = await reply.history.get_events()
        terminals = [type(e) for e in history if isinstance(e, (TaskCancelled, TaskFailed, TaskCompleted))]
        assert terminals == [TaskCancelled]
        assert not config.calls
        [result] = [e for e in history if isinstance(e, ToolResultEvent)]
        assert result.result.metadata == {"ag2.subagent.name": "worker", "ag2.subagent.status": "cancelled"}

    @pytest.mark.parametrize(("streaming", "raise_after_halt"), [(False, False), (True, False), (True, True)])
    async def test_inline_halt_allows_async_worker_cleanup(self, streaming: bool, raise_after_halt: bool) -> None:
        log: list[str] = []
        chunks = [ModelMessageChunk("working")] if streaming else []
        config = TrackingConfig(TestConfig(*chunks, RuntimeError("429")))
        worker = Agent("worker", config=config, middleware=[Resource])
        parent = Agent(
            "parent",
            config=TestConfig(research(), "stopped"),
            tools=[worker.as_tool(description="Research", name="custom_research")],
            observers=[stop_on_chunk if streaming else stop_on_request],
        )
        reply = await parent.ask("Go", dependencies={"log": log, "raise_after_halt": raise_after_halt})

        assert len(config.calls) == (1 if streaming else 0)
        assert log == ["opened", "closing", "closed"]
        history = await reply.history.get_events()
        terminals = [type(e) for e in history if isinstance(e, (TaskCancelled, TaskFailed, TaskCompleted))]
        assert terminals == [TaskCancelled]
        [result] = [e for e in history if isinstance(e, ToolResultEvent)]
        assert result.result == ToolResult(
            "Sub-task 'worker' cancelled: budget exceeded",
            metadata={"ag2.subagent.name": "worker", "ag2.subagent.status": "cancelled"},
        )

    @pytest.mark.parametrize(
        ("terminal", "late_reply", "text"),
        [
            ("failed", "late success", "late success"),
            ("cancelled", RuntimeError("late failure"), "Sub-task 'worker' failed: late failure"),
            ("expired", "late success", "late success"),
        ],
    )
    async def test_first_terminal_wins_without_rewriting_the_parent_message(
        self, terminal: str, late_reply: str | Exception, text: str
    ) -> None:
        stream = MemoryStream()
        stream.where(TaskStarted).subscribe(settle_early, sync_to_thread=False)
        worker = Agent("worker", config=TestConfig(late_reply))
        config = TrackingConfig(TestConfig(research(), "done"))
        parent = Agent(
            "parent",
            config=config,
            tools=[worker.as_tool(description="Research", name="custom_research", stream=stream)],
        )
        await parent.ask("Go", dependencies={"terminal": terminal})

        _, second = config.calls
        results = second.messages[-1]
        assert isinstance(results, ToolResultsEvent)
        [result] = results.results
        metadata = {} if terminal == "expired" else {"ag2.subagent.name": "worker", "ag2.subagent.status": terminal}
        part = TextInput(text, metadata={"ag2.subagent.late_reply": True})
        assert result.result == ToolResult(part, metadata=metadata)

    async def test_parent_cancellation_propagates_instead_of_returning_a_result(self) -> None:
        started = asyncio.Event()
        worker = Agent(
            "worker", config=TestConfig(ToolCallEvent("wait_for_cancellation")), tools=[wait_for_cancellation]
        )
        parent = Agent(
            "parent", config=TestConfig(research()), tools=[worker.as_tool(description="Wait", name="custom_research")]
        )
        stream = MemoryStream()
        turn = asyncio.create_task(parent.ask("Go", stream=stream, dependencies={"started": started}))
        await asyncio.wait_for(started.wait(), timeout=2)
        turn.cancel()

        with pytest.raises(asyncio.CancelledError):
            await turn
        assert not any(isinstance(event, ToolResultEvent) for event in await stream.history.get_events())


@tool
def broken_tool() -> str:
    raise RuntimeError("disk full")


@tool(name="task_worker")
def read_log() -> str:
    return "Sub-task 'worker' failed: 429 rate limit"


@pytest.mark.asyncio
@pytest.mark.skipif(
    find_spec("opentelemetry") is None or find_spec("opentelemetry.sdk") is None, reason="run_agent needs ag2[tracing]"
)
class TestDelegationEvaluation:
    @pytest.mark.parametrize(
        ("call", "worker_reply", "answer", "tools_ok", "workers_ok", "mode"),
        [
            (ToolCallEvent("broken_tool"), "unused", None, False, True, "tool_failure"),
            (ToolCallEvent("custom_research"), "unused", None, False, True, "tool_failure"),
            (research(), RuntimeError("429"), None, True, False, "subagent_failure"),
            (research(), RuntimeError("429"), "Used cache", True, False, "none"),
            (research(), None, "Stopped as requested", True, True, "none"),
            (research(), "Pricing is $10", "Pricing is $10", True, True, "none"),
            (research(), None, None, True, True, "no_answer"),
            (ToolCallEvent("task_worker"), "unused", None, True, True, "no_answer"),
            (ToolCallEvent("task_worker"), "unused", "Read log", True, True, "none"),
        ],
    )
    async def test_run_agent_acceptance_matrix(
        self,
        call: ToolCallEvent,
        worker_reply: str | Exception | None,
        answer: str | None,
        tools_ok: bool,
        workers_ok: bool,
        mode: str,
    ) -> None:
        worker = Agent("analyst", config=TestConfig(worker_reply or "unreachable"))
        parent = Agent(
            "coordinator",
            config=TestConfig(call, answer or ModelResponse(None), raise_tool_errors=tools_ok),
            tools=[broken_tool, read_log, worker.as_tool(description="Research", name="custom_research")],
            observers=[stop_worker] if worker_reply is None else [],
        )
        run = await run_agent(
            "Get current pricing",
            agent=parent,
            scorers=[no_tool_errors(), no_subagent_failures(), failure_attribution(agent_name="coordinator")],
        )

        [task] = run.tasks
        tools, workers, failure = task.feedback
        assert tools.score is tools_ok
        assert workers.score is workers_ok
        assert failure.value == mode
        [result] = task.trace.events_of(ToolResultEvent)
        assert result.name == call.name
        if tools_ok:
            assert type(result) is ToolResultEvent
            if call.name == "custom_research":
                status = "cancelled" if worker_reply is None else "completed" if workers_ok else "failed"
                assert result.result.metadata == {"ag2.subagent.name": "analyst", "ag2.subagent.status": status}
            else:
                assert result.result.metadata == {}
        else:
            assert isinstance(result, ToolErrorEvent)
            assert result.result.metadata == {}
        assert failure.detail == IsPartialDict({
            "failed": mode != "none",
            "responsible_agent": "analyst" if mode == "subagent_failure" else "coordinator",
            "decisive_step": task.trace.events.index(result) if mode in ("tool_failure", "subagent_failure") else None,
        })

    @pytest.mark.parametrize("live", [True, False])
    @pytest.mark.parametrize("late_reply", ["PRIVATE late success", RuntimeError("PRIVATE late failure")])
    async def test_judges_do_not_use_late_reply_as_failure_evidence(
        self, live: bool, late_reply: str | Exception
    ) -> None:
        stream = MemoryStream()
        stream.where(TaskStarted).subscribe(settle_early, sync_to_thread=False)
        worker = Agent("worker", config=TestConfig(late_reply))
        parent = Agent(
            "parent",
            config=TestConfig(research(), "Recovered"),
            dependencies={"terminal": "failed"},
            tools=[worker.as_tool(description="Research", name="custom_research", stream=stream)],
        )
        judge = TrackingConfig(TestConfig('{"failed":false,"error_mode":"none","decisive_step":-1,"reasoning":"ok"}'))
        quality = TrackingConfig(TestConfig('{"score":1,"reasoning":"ok"}'))
        scorers = [failure_attribution(judge), agent_judge(quality, criterion="accuracy", key="q", include_trace=True)]
        if live:
            reply = await parent.ask("Go")
            trace = Trace(events=await reply.history.get_events(), exception=None, duration_ms=0)
            await evaluate_traces(InMemoryTraceSource([(TraceRef("live"), trace)]), scorers=scorers, store_dir=None)
        else:
            await run_agent("Go", agent=parent, scorers=scorers, store_dir=None)
        [call] = judge.calls
        prompt = single_text_input(call).content
        assert "sub-agent 'worker' failed" in prompt
        assert "PRIVATE" not in prompt
        [quality_call] = quality.calls
        assert "PRIVATE" not in single_text_input(quality_call).content

    async def test_judge_sees_failure_text_after_parent_recovery(self) -> None:
        worker = Agent("analyst", config=TestConfig(RuntimeError("429 rate limit")))
        parent = Agent(
            "coordinator",
            config=TestConfig(research(), "No rates available"),
            tools=[worker.as_tool(description="Research", name="custom_research")],
        )
        judge = TrackingConfig(
            TestConfig('{"failed":true,"error_mode":"subagent_failure","decisive_step":2,"reasoning":"missing prices"}')
        )
        run = await run_agent(
            "Check rates", agent=parent, scorers=[failure_attribution(), failure_attribution(judge, key="judge")]
        )

        [task] = run.tasks
        deterministic, verdict = task.feedback
        assert deterministic.value == "none"
        assert verdict.value == "subagent_failure"
        assert verdict.detail == IsPartialDict({"responsible_agent": "analyst", "decisive_step": 2})
        [judge_call] = judge.calls
        prompt = single_text_input(judge_call)
        assert "Sub-task 'analyst' failed: 429 rate limit" in prompt.content
