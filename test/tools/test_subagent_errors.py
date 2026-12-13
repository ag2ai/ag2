# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for failed and cancelled subagent delegations (#3825, #3009)."""

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

import pytest

from ag2 import Agent, Context, MemoryStream, Toolkit, observer, tool
from ag2._telemetry_consts import ATTR_SPAN_TYPE, SPAN_TYPE_LLM, SPAN_TYPE_TOOL
from ag2.eval import Feedback, Trace
from ag2.eval.dataset.task import Task
from ag2.eval.runtime._capture import EventCapture
from ag2.eval.scorers import failure_attribution, no_tool_errors
from ag2.eval.sources._spans import SpanData, SpanEvent, spans_to_trace
from ag2.events import (
    BaseEvent,
    ChildEvent,
    HaltEvent,
    ModelMessage,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.exceptions import HumanInputNotProvidedError
from ag2.middleware import BaseMiddleware, LLMCall, ToolExecution, ToolResultType
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.subagents import subagent_tool


class _StartedSignal(BaseEvent):
    __conversational__ = False


async def _cancellable_work(ctx: Context) -> str:
    """Block until halted so tests can exercise subagent cancellation."""
    await ctx.send(_StartedSignal())
    await asyncio.Event().wait()
    return "unreachable"


@dataclass
class _HaltOnSignal:
    reason: str

    async def handle(self, event: BaseEvent) -> None:
        if isinstance(event, ChildEvent) and isinstance(event.inner, _StartedSignal):
            await event.origin.send(HaltEvent(reason=self.reason, source="test"))


@dataclass
class _SpanRecorderState:
    spans: list[SpanData] = field(default_factory=list)
    tool_results: list[ToolResultType] = field(default_factory=list)
    counter: int = 0

    def next_id(self) -> tuple[str, int]:
        self.counter += 1
        return f"span-{self.counter}", self.counter * 1_000_000


class _SpanRecorder(BaseMiddleware):
    """SDK-free middleware matching ``TelemetryMiddleware``'s span-status contract."""

    def __init__(self, event: BaseEvent, context: Context, *, state: _SpanRecorderState) -> None:
        super().__init__(event, context)
        self._state = state

    async def on_llm_call(self, call_next: LLMCall, events: list[BaseEvent], context: Context) -> ModelResponse:
        span_id, start_ns = self._state.next_id()
        response = await call_next(events, context)
        attrs: dict[str, Any] = {ATTR_SPAN_TYPE: SPAN_TYPE_LLM}
        if response.content is not None:
            attrs["gen_ai.output.messages"] = json.dumps([{"role": "assistant", "content": response.content}])
        self._state.spans.append(
            SpanData(
                name="chat",
                span_id=span_id,
                parent_id=None,
                start_ns=start_ns,
                end_ns=start_ns + 500_000,
                attributes=attrs,
                status="OK",
            )
        )
        return response

    async def on_tool_execution(
        self, call_next: ToolExecution, event: ToolCallEvent, context: Context
    ) -> ToolResultType:
        span_id, start_ns = self._state.next_id()
        result = await call_next(event, context)
        self._state.tool_results.append(result)
        attrs: dict[str, Any] = {
            ATTR_SPAN_TYPE: SPAN_TYPE_TOOL,
            "gen_ai.tool.name": event.name,
            "gen_ai.tool.call.id": event.id,
            "gen_ai.tool.call.arguments": event.arguments,
        }
        if isinstance(result, ToolErrorEvent):
            self._state.spans.append(
                SpanData(
                    name=f"execute_tool {event.name}",
                    span_id=span_id,
                    parent_id=None,
                    start_ns=start_ns,
                    end_ns=start_ns + 500_000,
                    attributes=attrs,
                    status="ERROR",
                    events=(SpanEvent("exception", {"exception.message": str(result.error)}),),
                )
            )
        else:
            if isinstance(result, ToolResultEvent) and result.result.parts:
                attrs["gen_ai.tool.call.result"] = "\n".join(
                    p.content for p in result.result.parts if isinstance(p, TextInput)
                )
            self._state.spans.append(
                SpanData(
                    name=f"execute_tool {event.name}",
                    span_id=span_id,
                    parent_id=None,
                    start_ns=start_ns,
                    end_ns=start_ns + 500_000,
                    attributes=attrs,
                    status="OK",
                )
            )
        return result


class _SpanRecorderFactory:
    def __init__(self, state: _SpanRecorderState) -> None:
        self._state = state

    def __call__(self, event: BaseEvent, context: Context) -> BaseMiddleware:
        return _SpanRecorder(event, context, state=self._state)


async def _score(scorer: Any, trace: Trace, *, body: str | None = None) -> list[Feedback]:
    return await scorer(
        inputs={"input": "Delegate task"},
        outputs={"body": body} if body is not None else {},
        reference_outputs=None,
        trace=trace,
        task=Task(task_id="t1", inputs={"input": "Delegate task"}),
    )


@pytest.mark.asyncio
async def test_failed_subagent_model_call_emits_tool_error_and_preserves_parent_message() -> None:
    """A failed subagent emits ToolErrorEvent while still sending a non-empty message to the parent LLM (#3009)."""
    cause = RuntimeError("provider outage")
    worker = Agent("worker", config=TestConfig(cause))
    parent_config = TrackingConfig(
        TestConfig(
            ToolCallEvent(name="task_worker", arguments='{"objective": "fetch data"}'),
            "recovered",
            raise_tool_errors=False,
        )
    )
    parent = Agent("parent", config=parent_config, tools=[worker.as_tool(description="Fetch data")])
    stream = MemoryStream()

    reply = await parent.ask("Go", stream=stream)

    assert reply.body == "recovered"

    # Second LLM call receives the ToolResultsEvent containing a ToolErrorEvent with the non-empty failure text.
    results_event = parent_config.mock.call_args_list[1].args[0]
    assert isinstance(results_event, ToolResultsEvent)
    [tool_error] = results_event.results
    assert isinstance(tool_error, ToolErrorEvent)
    assert tool_error.name == "task_worker"
    assert isinstance(tool_error.error, RuntimeError)
    assert str(tool_error.error) == "Sub-task 'worker' failed: provider outage"
    assert tool_error.error.__cause__ is cause
    assert tool_error.result.parts == [TextInput("Sub-task 'worker' failed: provider outage")]

    # Parent stream history also records the ToolErrorEvent directly.
    stream_errors = [e for e in await stream.history.get_events() if isinstance(e, ToolErrorEvent)]
    assert len(stream_errors) == 1
    assert stream_errors[0] == tool_error


@pytest.mark.asyncio
async def test_failed_subagent_raises_under_default_test_config() -> None:
    """Under TestConfig's default raise_tool_errors=True, a failed subagent behaves like a failing @tool."""
    cause = RuntimeError("provider outage")
    worker = Agent("worker", config=TestConfig(cause))
    parent = Agent(
        "parent",
        config=TestConfig(
            ToolCallEvent(name="task_worker", arguments='{"objective": "fetch data"}'),
            "unreachable",
        ),
        tools=[worker.as_tool(description="Fetch data")],
    )

    with pytest.raises(RuntimeError, match=r"^Sub-task 'worker' failed: provider outage$") as exc_info:
        await parent.ask("Go")

    assert exc_info.value.__cause__ is cause


@pytest.mark.asyncio
async def test_cancelled_subagent_emits_tool_error_and_preserves_parent_message() -> None:
    """A cancelled subagent emits ToolErrorEvent while still returning the cancellation message to the parent LLM."""
    worker = Agent(
        "worker",
        config=TestConfig(ToolCallEvent(name="_cancellable_work", arguments="{}")),
        tools=[_cancellable_work],
    )
    parent_config = TrackingConfig(
        TestConfig(
            ToolCallEvent(name="delegate_worker", arguments='{"objective": "run long job"}'),
            "parent survived",
            raise_tool_errors=False,
        )
    )
    parent = Agent(
        "parent",
        config=parent_config,
        tools=[subagent_tool(worker, description="Run job", name="delegate_worker")],
    )
    stream = MemoryStream()

    reply = await asyncio.wait_for(
        parent.ask("Go", stream=stream, observers=[observer(callback=_HaltOnSignal("budget exceeded").handle)]),
        timeout=2,
    )

    assert reply.body == "parent survived"

    results_event = parent_config.mock.call_args_list[1].args[0]
    assert isinstance(results_event, ToolResultsEvent)
    [tool_error] = results_event.results
    assert isinstance(tool_error, ToolErrorEvent)
    assert tool_error.name == "delegate_worker"
    assert isinstance(tool_error.error, RuntimeError)
    assert str(tool_error.error) == "Sub-task 'worker' cancelled: budget exceeded"
    assert isinstance(tool_error.error.__cause__, RuntimeError)
    assert str(tool_error.error.__cause__) == "budget exceeded"
    assert tool_error.result.parts == [TextInput("Sub-task 'worker' cancelled: budget exceeded")]

    stream_errors = [e for e in await stream.history.get_events() if isinstance(e, ToolErrorEvent)]
    assert len(stream_errors) == 1
    assert stream_errors[0] == tool_error


@pytest.mark.asyncio
async def test_no_tool_errors_fails_on_failed_subagent_and_passes_on_success() -> None:
    failing_worker = Agent("worker", config=TestConfig(RuntimeError("upstream 503")))
    parent = Agent(
        "parent",
        config=TestConfig(
            ToolCallEvent(name="task_worker", arguments='{"objective": "check status"}'),
            "fallback",
            raise_tool_errors=False,
        ),
        tools=[failing_worker.as_tool(description="Check status")],
    )
    capture = EventCapture()
    await parent.ask("Go", observers=[capture])
    trace = Trace(events=capture.events, exception=None, duration_ms=0)

    assert await _score(no_tool_errors(), trace, body="fallback") == [Feedback(key="no_tool_errors", score=False)]

    ok_worker = Agent("worker", config=TestConfig("healthy"))
    ok_parent = Agent(
        "parent",
        config=TestConfig(
            ToolCallEvent(name="task_worker", arguments='{"objective": "check status"}'),
            "all good",
        ),
        tools=[ok_worker.as_tool(description="Check status")],
    )
    ok_capture = EventCapture()
    await ok_parent.ask("Go", observers=[ok_capture])
    ok_trace = Trace(events=ok_capture.events, exception=None, duration_ms=0)

    assert await _score(no_tool_errors(), ok_trace, body="all good") == [Feedback(key="no_tool_errors", score=True)]


@pytest.mark.asyncio
async def test_no_tool_errors_fails_on_cancelled_subagent() -> None:
    worker = Agent(
        "worker",
        config=TestConfig(ToolCallEvent(name="_cancellable_work", arguments="{}")),
        tools=[_cancellable_work],
    )
    parent = Agent(
        "parent",
        config=TestConfig(
            ToolCallEvent(name="task_worker", arguments='{"objective": "long task"}'),
            "handled",
            raise_tool_errors=False,
        ),
        tools=[worker.as_tool(description="Long task")],
    )
    capture = EventCapture()
    await asyncio.wait_for(
        parent.ask("Go", observers=[capture, observer(callback=_HaltOnSignal("stopped").handle)]),
        timeout=2,
    )
    trace = Trace(events=capture.events, exception=None, duration_ms=0)

    assert await _score(no_tool_errors(), trace, body="handled") == [Feedback(key="no_tool_errors", score=False)]


@pytest.mark.asyncio
async def test_failure_attribution_reports_tool_failure_on_failed_subagent_without_answer() -> None:
    worker = Agent("worker", config=TestConfig(RuntimeError("upstream 503")))
    parent = Agent(
        "parent",
        config=TestConfig(
            ToolCallEvent(name="task_worker", arguments='{"objective": "check status"}'),
            ModelResponse(message=None),
            raise_tool_errors=False,
        ),
        tools=[worker.as_tool(description="Check status")],
    )
    capture = EventCapture()
    await parent.ask("Go", observers=[capture])
    trace = Trace(events=capture.events, exception=None, duration_ms=0)

    [fb] = await _score(failure_attribution(), trace)
    assert fb.value == "tool_failure"
    assert fb.detail is not None
    assert fb.detail["failed"] is True
    assert fb.detail["error_mode"] == "tool_failure"
    decisive_step = fb.detail["decisive_step"]
    assert isinstance(decisive_step, int)
    assert isinstance(trace.events[decisive_step], ToolErrorEvent)
    assert trace.events[decisive_step].name == "task_worker"


@pytest.mark.asyncio
async def test_failure_attribution_reports_tool_failure_on_cancelled_subagent_without_answer() -> None:
    worker = Agent(
        "worker",
        config=TestConfig(ToolCallEvent(name="_cancellable_work", arguments="{}")),
        tools=[_cancellable_work],
    )
    parent = Agent(
        "parent",
        config=TestConfig(
            ToolCallEvent(name="task_worker", arguments='{"objective": "long task"}'),
            ModelResponse(message=None),
            raise_tool_errors=False,
        ),
        tools=[worker.as_tool(description="Long task")],
    )
    capture = EventCapture()
    await asyncio.wait_for(
        parent.ask("Go", observers=[capture, observer(callback=_HaltOnSignal("stopped").handle)]),
        timeout=2,
    )
    trace = Trace(events=capture.events, exception=None, duration_ms=0)

    [fb] = await _score(failure_attribution(), trace)
    assert fb.value == "tool_failure"
    assert fb.detail is not None
    assert fb.detail["failed"] is True
    decisive_step = fb.detail["decisive_step"]
    assert isinstance(decisive_step, int)
    assert isinstance(trace.events[decisive_step], ToolErrorEvent)


@pytest.mark.asyncio
async def test_failure_attribution_reports_none_when_parent_recovers_from_failed_subagent() -> None:
    worker = Agent("worker", config=TestConfig(RuntimeError("upstream 503")))
    parent = Agent(
        "parent",
        config=TestConfig(
            ToolCallEvent(name="task_worker", arguments='{"objective": "check status"}'),
            ModelResponse(ModelMessage("Recovered with fallback.")),
            raise_tool_errors=False,
        ),
        tools=[worker.as_tool(description="Check status")],
    )
    capture = EventCapture()
    reply = await parent.ask("Go", observers=[capture])
    trace = Trace(events=capture.events, exception=None, duration_ms=0)

    [fb] = await _score(failure_attribution(), trace, body=reply.body)
    assert fb.value == "none"
    assert fb.detail is not None
    assert fb.detail["failed"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["failed", "cancelled"])
async def test_tool_span_marks_error_and_rebuilds_trace_for_failed_and_cancelled_subagent(mode: str) -> None:
    """Tool middleware sees ToolErrorEvent, marks the tool span ERROR, and spans_to_trace grades identically."""
    if mode == "failed":
        worker = Agent("worker", config=TestConfig(RuntimeError("provider outage")))
        expected_msg = "Sub-task 'worker' failed: provider outage"
        extra_observers: list[Any] = []
    else:
        worker = Agent(
            "worker",
            config=TestConfig(ToolCallEvent(name="_cancellable_work", arguments="{}")),
            tools=[_cancellable_work],
        )
        expected_msg = "Sub-task 'worker' cancelled: budget exceeded"
        extra_observers = [observer(callback=_HaltOnSignal("budget exceeded").handle)]

    recorder = _SpanRecorderState()
    parent = Agent(
        "parent",
        config=TestConfig(
            ToolCallEvent(id="call-sub-1", name="task_worker", arguments='{"objective": "work"}'),
            ModelResponse(message=None),
            raise_tool_errors=False,
        ),
        tools=[worker.as_tool(description="Work")],
        middleware=[_SpanRecorderFactory(recorder)],
    )
    capture = EventCapture()

    await asyncio.wait_for(parent.ask("Go", observers=[capture, *extra_observers]), timeout=2)

    assert len(recorder.tool_results) == 1
    assert isinstance(recorder.tool_results[0], ToolErrorEvent)

    tool_spans = [s for s in recorder.spans if s.attributes.get(ATTR_SPAN_TYPE) == SPAN_TYPE_TOOL]
    assert len(tool_spans) == 1
    assert tool_spans[0].status == "ERROR"
    assert "gen_ai.tool.call.result" not in tool_spans[0].attributes
    assert tool_spans[0].events == (SpanEvent("exception", {"exception.message": expected_msg}),)

    live_trace = Trace(events=capture.events, exception=None, duration_ms=0)
    span_trace = spans_to_trace(recorder.spans)

    live_errors = live_trace.events_of(ToolErrorEvent, name="task_worker")
    span_errors = span_trace.events_of(ToolErrorEvent, name="task_worker")
    assert len(live_errors) == len(span_errors) == 1
    assert span_errors[0] == live_errors[0]
    assert str(span_errors[0].error) == expected_msg

    assert await _score(no_tool_errors(), live_trace) == [Feedback(key="no_tool_errors", score=False)]
    assert await _score(no_tool_errors(), span_trace) == [Feedback(key="no_tool_errors", score=False)]

    [live_attr] = await _score(failure_attribution(), live_trace)
    [span_attr] = await _score(failure_attribution(), span_trace)
    assert live_attr.value == span_attr.value == "tool_failure"


@pytest.mark.asyncio
async def test_tool_middleware_inside_toolkit_observes_subagent_tool_error() -> None:
    seen: list[ToolResultType] = []

    async def observe(call_next: ToolExecution, event: ToolCallEvent, context: Context) -> ToolResultType:
        result = await call_next(event, context)
        seen.append(result)
        return result

    worker = Agent("worker", config=TestConfig(RuntimeError("boom")))
    toolkit = Toolkit(worker.as_tool(description="Work"), middleware=[observe])
    parent = Agent(
        "parent",
        config=TestConfig(
            ToolCallEvent(name="task_worker", arguments='{"objective": "work"}'),
            "done",
            raise_tool_errors=False,
        ),
        tools=[toolkit],
    )

    reply = await parent.ask("Go")

    assert reply.body == "done"
    assert len(seen) == 1
    assert isinstance(seen[0], ToolErrorEvent)
    assert str(seen[0].error) == "Sub-task 'worker' failed: boom"


@pytest.mark.asyncio
async def test_pre_delegation_validation_error_and_human_input_error_stay_distinct() -> None:
    worker = Agent("worker", config=TestConfig("never reached"))
    parent_config = TrackingConfig(
        TestConfig(
            ToolCallEvent(name="task_worker", arguments="{}"),
            "recovered",
            raise_tool_errors=False,
        )
    )
    parent = Agent("parent", config=parent_config, tools=[worker.as_tool(description="Work")])

    reply = await parent.ask("Go")

    assert reply.body == "recovered"
    [err] = parent_config.mock.call_args_list[1].args[0].results
    assert isinstance(err, ToolErrorEvent)
    assert not str(err.error).startswith("Sub-task 'worker' failed:")

    @tool
    async def ask_human(ctx: Context) -> str:
        return await ctx.input("Need input", timeout=1.0)

    asking_worker = Agent(
        "asker", config=TestConfig(ToolCallEvent(name="ask_human", arguments="{}")), tools=[ask_human]
    )
    asking_parent = Agent(
        "parent",
        config=TestConfig(
            ToolCallEvent(name="task_asker", arguments='{"objective": "ask"}'),
            "unreachable",
            raise_tool_errors=False,
        ),
        tools=[asking_worker.as_tool(description="Ask")],
    )

    with pytest.raises(HumanInputNotProvidedError):
        await asking_parent.ask("Go")


@pytest.mark.asyncio
async def test_parent_cancellation_still_propagates_instead_of_tool_error() -> None:
    started = asyncio.Event()

    async def notify_started(event: BaseEvent) -> None:
        if isinstance(event, ChildEvent) and isinstance(event.inner, _StartedSignal):
            started.set()

    worker = Agent(
        "worker",
        config=TestConfig(ToolCallEvent(name="_cancellable_work", arguments="{}")),
        tools=[_cancellable_work],
    )
    parent = Agent(
        "parent",
        config=TestConfig(
            ToolCallEvent(name="task_worker", arguments='{"objective": "wait"}'),
            "unreachable",
            raise_tool_errors=False,
        ),
        tools=[worker.as_tool(description="Wait")],
    )
    stream = MemoryStream()

    turn = asyncio.create_task(parent.ask("Go", stream=stream, observers=[observer(callback=notify_started)]))
    await asyncio.wait_for(started.wait(), timeout=2)
    turn.cancel()

    with pytest.raises(asyncio.CancelledError):
        await turn

    assert [e for e in await stream.history.get_events() if isinstance(e, ToolErrorEvent)] == []
