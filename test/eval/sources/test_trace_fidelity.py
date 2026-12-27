# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Live round-trip fidelity: a Trace reconstructed from spans must match the
Trace captured from the in-memory event stream, on what scorers actually read.

Runs a real (mocked-LLM) agent with ``TelemetryMiddleware`` while capturing
both the live event stream (``EventCapture`` — the runner's substrate) and the
emitted spans. The two Traces are compared on scorer-relevant projections, so
a divergence between what telemetry emits and what scorers expect surfaces here
rather than silently scoring a replayed trace incorrectly.
"""

from collections.abc import Sequence
from copy import copy

import pytest
from dirty_equals import HasAttributes, IsInstance, IsJson, IsStr

pytest.importorskip("opentelemetry.sdk")

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ag2 import Agent, Context, observer
from ag2.eval import (
    InMemoryTraceSource,
    Scorer,
    TaskResult,
    TraceRef,
    evaluate_traces,
    readable_spans_to_trace,
    run_agent,
    scorer,
)
from ag2.eval.runtime._capture import EventCapture
from ag2.eval.scorers import failure_attribution, no_subagent_failures, no_tool_errors, tool_called
from ag2.eval.trace import TokenUsage, Trace
from ag2.events import (
    BaseEvent,
    ModelMessage,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolResult,
    ToolResultEvent,
    Usage,
    UsageEvent,
)
from ag2.middleware import AgentTurn, BaseMiddleware, LLMCall
from ag2.middleware.builtin.telemetry import TelemetryMiddleware
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import tool
from ag2.usage import UsageReport


def _live_trace(capture: EventCapture) -> Trace:
    return Trace(events=capture.events, exception=None, duration_ms=0)


@pytest.mark.asyncio
async def test_source_usage_identity_survives_instrumentation_of_all_ancestors(otel_provider) -> None:
    exporter, provider = otel_provider
    leaf = Agent(
        "leaf",
        config=TestConfig(ModelResponse(ModelMessage("done"), usage=Usage(prompt_tokens=3, completion_tokens=1))),
        middleware=[TelemetryMiddleware(tracer_provider=provider, agent_name="leaf")],
    )
    worker = Agent(
        "worker",
        config=TestConfig(
            ToolCallEvent(name="task_leaf", arguments='{"objective":"work"}'),
            ModelResponse(ModelMessage("done"), usage=Usage(prompt_tokens=2, completion_tokens=1)),
        ),
        tools=[leaf.as_tool(description="Work")],
        middleware=[TelemetryMiddleware(tracer_provider=provider, agent_name="worker")],
    )
    root = Agent(
        "root",
        config=TestConfig(
            ToolCallEvent(name="task_worker", arguments='{"objective":"work"}'),
            ModelResponse(ModelMessage("done"), usage=Usage(prompt_tokens=1, completion_tokens=1)),
        ),
        tools=[worker.as_tool(description="Work")],
        middleware=[TelemetryMiddleware(tracer_provider=provider, agent_name="root")],
    )
    reply = await root.ask("start")
    trace = readable_spans_to_trace(exporter.get_finished_spans())
    assert trace.tokens == TokenUsage(input=6, output=3)
    assert len(trace.events_of(UsageEvent)) == 3
    assert (await reply.usage()).total == Usage(prompt_tokens=6, completion_tokens=3)


@pytest.fixture()
def otel_provider() -> tuple[InMemorySpanExporter, TracerProvider]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter, provider


async def _run_and_replay(
    lead: Agent, exporter: InMemorySpanExporter, *scorers: Scorer
) -> tuple[TaskResult, TaskResult]:
    run = await run_agent("Go", agent=lead, scorers=scorers, span_processors=[SimpleSpanProcessor(exporter)])
    trace = readable_spans_to_trace(exporter.get_finished_spans())
    source = InMemoryTraceSource([(TraceRef("replay"), trace)])
    replay = await evaluate_traces(source, scorers=scorers, store_dir=None)
    [live_task] = run.tasks
    [replayed_task] = replay.tasks
    return live_task, replayed_task


@scorer
def answer_text(outputs: dict[str, str]) -> str:
    return outputs.get("body", "(absent)")


@tool
def cache(repeat: int = 1) -> ToolResult:
    return ToolResult("cached answer" * repeat, final=True)


@tool
def unavailable() -> str:
    raise RuntimeError("offline")


@tool
def audit() -> str:
    return "logged"


@observer(ModelResponse)
async def audit_reply(event: ModelResponse, ctx: Context) -> None:
    await ctx.send(ToolCallEvent("audit"))


@pytest.mark.asyncio
async def test_observer_tool_does_not_replace_the_model_answer(otel_provider) -> None:
    exporter, _ = otel_provider
    agent = Agent("lead", config=TestConfig("done"), tools=[audit], observers=[audit_reply])
    for task in await _run_and_replay(agent, exporter, tool_called("audit"), answer_text):
        called, answer = task.feedback
        assert (called.score, answer.value) == (True, "done")


class CopyResponse(BaseMiddleware):
    async def on_llm_call(self, call_next: LLMCall, events: Sequence[BaseEvent], context: Context) -> ModelResponse:
        return copy(await call_next(events, context))


class DropAnswer(BaseMiddleware):
    async def on_turn(self, call_next: AgentTurn, event: BaseEvent, context: Context) -> ModelResponse:
        response = await call_next(event, context)
        return ModelResponse(None, response_force=response.response_force)


class RejectTurn(BaseMiddleware):
    async def on_turn(self, call_next: AgentTurn, event: BaseEvent, context: Context) -> ModelResponse:
        await call_next(event, context)
        raise RuntimeError("rejected by middleware")


class Fallback(BaseMiddleware):
    async def on_turn(self, call_next: AgentTurn, event: BaseEvent, context: Context) -> ModelResponse:
        try:
            return await call_next(event, context)
        except RuntimeError:
            return ModelResponse(ModelMessage("cached"))


@pytest.mark.asyncio
class TestDelegationReplay:
    async def test_outer_middleware_recovery_survives_replay(self, otel_provider) -> None:
        exporter, _ = otel_provider
        worker = Agent("worker", config=TestConfig(RuntimeError("429")))
        lead = Agent(
            "lead",
            tools=[worker.as_tool(description="Research")],
            config=TestConfig(ToolCallEvent("task_worker", arguments='{"objective":"go"}'), RuntimeError("offline")),
            middleware=[Fallback],
        )
        for task in await _run_and_replay(lead, exporter, no_subagent_failures(), failure_attribution(), answer_text):
            workers, failure, answer = task.feedback
            assert (workers.score, failure.value, answer.value) == (False, "none", "cached")

    @pytest.mark.parametrize("delegate", [False, True])
    async def test_middleware_can_discard_a_final_tool_answer(self, otel_provider, delegate: bool) -> None:
        exporter, _ = otel_provider
        worker = Agent("worker", config=TestConfig(RuntimeError("429")))
        call = (
            ToolCallEvent("task_worker", arguments='{"objective":"go"}') if delegate else ToolCallEvent("unavailable")
        )
        lead = Agent(
            "lead",
            tools=[worker.as_tool(description="Research"), unavailable, cache],
            config=TestConfig(call, ToolCallEvent("cache"), raise_tool_errors=delegate),
            middleware=[DropAnswer],
        )
        for task in await _run_and_replay(lead, exporter, failure_attribution(), answer_text):
            failure, answer = task.feedback
            assert failure.value == ("subagent_failure" if delegate else "tool_failure")
            assert answer.value == "(absent)"

    @pytest.mark.parametrize("capture", [False, True])
    @pytest.mark.parametrize("recover", [False, True])
    async def test_failure_survives_missing_or_truncated_content(
        self, otel_provider, capture: bool, recover: bool
    ) -> None:
        exporter, provider = otel_provider
        worker = Agent("worker", config=TestConfig(RuntimeError("quota exhausted")))
        lead = Agent(
            "lead",
            tools=[worker.as_tool(description="Research"), cache],
            config=TestConfig(
                ToolCallEvent("task_worker", arguments='{"objective":"go"}'),
                ToolCallEvent("cache") if recover else ModelResponse(None),
            ),
            middleware=[
                TelemetryMiddleware(tracer_provider=provider, capture_content=capture, max_tool_result_chars=20)
            ],
        )
        await lead.ask("Go")
        spans = exporter.get_finished_spans()
        trace = readable_spans_to_trace(spans)
        [result] = trace.events_of(ToolResultEvent, name="task_worker")
        part = TextInput("Sub-ta...[truncated]", metadata={"truncated": True}) if capture else TextInput("")
        assert result.result == ToolResult(
            part, metadata={"ag2.subagent.name": "worker", "ag2.subagent.status": "failed"}
        )
        if not capture:
            assert all("cached answer" not in span.to_json() for span in spans)
        source = InMemoryTraceSource([(TraceRef("replay"), trace)])
        run = await evaluate_traces(
            source, scorers=[no_subagent_failures(), failure_attribution(), answer_text], store_dir=None
        )
        [task] = run.tasks
        workers, failure, answer = task.feedback
        assert answer.value == ("cached answer" if capture and recover else "(absent)")
        assert workers.score is False
        assert failure.value == ("none" if recover else "subagent_failure")

    @pytest.mark.parametrize("answer", ["", "x" * 9000], ids=["empty", "incomplete"])
    async def test_model_answer_is_not_a_final_tool_result(self, otel_provider, answer: str) -> None:
        exporter, _ = otel_provider
        response = ModelResponse(ModelMessage(answer), response_force=True, finish_reason="incomplete")
        lead = Agent("lead", config=TestConfig(response))
        for task in await _run_and_replay(lead, exporter, answer_text):
            [feedback] = task.feedback
            assert feedback.value == answer

    async def test_final_tool_answer_stays_capped_in_live_and_replayed_outputs(self, otel_provider) -> None:
        exporter, _ = otel_provider
        lead = Agent("lead", tools=[cache], config=TestConfig(ToolCallEvent("cache", arguments='{"repeat":1000}')))
        for task in await _run_and_replay(lead, exporter, answer_text):
            [feedback] = task.feedback
            assert feedback.value == IsStr(regex=r".*\.\.\.\[truncated\]$", min_length=8192, max_length=8192)

    @pytest.mark.parametrize("recover", [False, True])
    async def test_outer_turn_decides_outcome_with_stacked_telemetry(self, otel_provider, recover: bool) -> None:
        exporter, provider = otel_provider
        lead = Agent(
            "lead",
            config=TestConfig(RuntimeError("offline") if recover else "draft"),
            middleware=[TelemetryMiddleware(tracer_provider=provider), Fallback if recover else RejectTurn],
        )
        for task in await _run_and_replay(lead, exporter, failure_attribution(), answer_text):
            failure, answer = task.feedback
            assert failure.value == ("none" if recover else "crash")
            if recover:
                assert answer.value == "cached"

    @pytest.mark.parametrize("use_runner", [False, True])
    async def test_two_recordings_of_one_turn_do_not_hide_the_failure(self, otel_provider, use_runner: bool) -> None:
        exporter, provider = otel_provider
        worker = Agent("worker", config=TestConfig(RuntimeError("429")))
        lead = Agent(
            "lead",
            tools=[worker.as_tool(description="Research")],
            config=TestConfig(ToolCallEvent("task_worker", arguments='{"objective":"go"}'), ModelResponse(None)),
            middleware=[TelemetryMiddleware(tracer_provider=provider)],
        )
        scorers = [no_subagent_failures(), failure_attribution()]
        tasks: tuple[TaskResult, ...]
        if use_runner:
            tasks = await _run_and_replay(lead, exporter, *scorers)
        else:
            await lead.ask("Go", middleware=[TelemetryMiddleware(tracer_provider=provider)])
            trace = readable_spans_to_trace(exporter.get_finished_spans())
            source = InMemoryTraceSource([(TraceRef("replay"), trace)])
            tasks = (await evaluate_traces(source, scorers=scorers, store_dir=None)).tasks
        for task in tasks:
            workers, failure = task.feedback
            assert (workers.score, failure.value) == (False, "subagent_failure")

    @pytest.mark.parametrize(
        ("calls", "nested", "reply"), [(1, False, "ready"), (2, False, "updated"), (2, True, "updated")]
    )
    async def test_worker_export_grades_its_own_reply_and_direct_delegations(
        self, otel_provider, calls: int, nested: bool, reply: str
    ) -> None:
        exporter, provider = otel_provider
        leaf = Agent("leaf", config=TestConfig(RuntimeError("429")))
        worker = Agent(
            "worker",
            tools=[leaf.as_tool(description="Research")],
            config=TestConfig(
                ToolCallEvent("task_leaf", arguments='{"objective":"go"}'), "ready", "updated", persistent=True
            ),
            middleware=[TelemetryMiddleware(tracer_provider=provider)],
        )
        delegate = worker.as_tool(description="Research")
        if nested:
            middle = Agent(
                "middle",
                tools=[delegate],
                config=TestConfig(ToolCallEvent("task_worker", arguments='{"objective":"go"}'), "ok"),
            )
            delegate = middle.as_tool(description="Research")
        requests = [ToolCallEvent(delegate.name, arguments='{"objective":"go"}') for _ in range(calls)]
        lead = Agent("lead", tools=[delegate], config=TestConfig(*requests, "done"))
        parent_exporter = InMemorySpanExporter()
        await run_agent("Go", agent=lead, span_processors=[SimpleSpanProcessor(parent_exporter)])

        worker_spans = exporter.get_finished_spans()
        for spans, expected in (
            (worker_spans, (False, "none", reply)),
            (parent_exporter.get_finished_spans() + worker_spans, (True, "none", "done")),
        ):
            source = InMemoryTraceSource([(TraceRef("replay"), readable_spans_to_trace(spans))])
            run = await evaluate_traces(
                source, scorers=[no_subagent_failures(), failure_attribution(), answer_text], store_dir=None
            )
            [task] = run.tasks
            workers, failure, answer = task.feedback
            assert (workers.score, failure.value, answer.value) == expected

    async def test_only_direct_delegations_reach_the_parent_judge(self, otel_provider) -> None:
        exporter, provider = otel_provider
        leaf = Agent("leaf", config=TestConfig(RuntimeError("private failure")))
        nested = ToolCallEvent("task_leaf", arguments='{"objective":"private objective"}')
        worker = Agent(
            "worker",
            tools=[leaf.as_tool(description="Research")],
            config=TestConfig(
                ModelResponse(ModelMessage("private plan"), tool_calls=ToolCallsEvent([nested])), "ready"
            ),
            middleware=[TelemetryMiddleware(tracer_provider=provider)],
        )
        answer = "x" * 9000 + "end of model answer"
        lead = Agent(
            "lead",
            tools=[worker.as_tool(description="Research")],
            config=TestConfig(ToolCallEvent("task_worker", arguments='{"objective":"go"}'), answer),
            middleware=[CopyResponse, TelemetryMiddleware(tracer_provider=provider)],
        )
        # The network envelope makes the two agents siblings rather than nested spans.
        await lead.ask(
            "Go", dependencies={"ag2.otel.traceparent": "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01"}
        )
        trace = readable_spans_to_trace(exporter.get_finished_spans())
        assert trace.events_of(ToolCallEvent, name="task_leaf")
        source = InMemoryTraceSource([(TraceRef("replay"), trace)])
        judge = TrackingConfig(TestConfig('{"failed":false,"error_mode":"none","decisive_step":-1,"reasoning":"ok"}'))
        run = await evaluate_traces(
            source, scorers=[no_subagent_failures(), failure_attribution(judge)], store_dir=None
        )
        [task] = run.tasks
        workers, failure = task.feedback
        assert (workers.score, failure.value) == (True, "none")
        [request] = judge.calls
        [prompt] = request.input_texts
        assert "private" not in prompt
        assert "sub-agent 'worker' completed" in prompt
        assert f"## Final answer\n{answer}" in prompt


@pytest.mark.asyncio()
async def test_llm_only_run_tokens_and_response_match(otel_provider) -> None:
    exporter, provider = otel_provider
    agent = Agent(
        "assistant",
        config=TestConfig(
            ModelResponse(message=ModelMessage("Hello there!"), usage=Usage(prompt_tokens=11, completion_tokens=4))
        ),
        middleware=[TelemetryMiddleware(tracer_provider=provider, agent_name="assistant", model_name="mock")],
    )
    capture = EventCapture()

    await agent.ask("Hi", observers=[capture])

    live = _live_trace(capture)
    spans = readable_spans_to_trace(exporter.get_finished_spans())

    assert len(spans.events_of(ModelResponse)) == len(live.events_of(ModelResponse))
    assert spans.tokens == live.tokens
    assert spans.tokens.input == 11
    assert spans.tokens.output == 4
    assert spans.events_of(ModelResponse)[-1].content == live.events_of(ModelResponse)[-1].content


@pytest.mark.asyncio()
async def test_tool_run_tool_calls_and_results_match(otel_provider) -> None:
    exporter, provider = otel_provider

    @tool
    def get_weather(city: str) -> str:
        return f"Sunny in {city}"

    agent = Agent(
        "weather",
        config=TestConfig([ToolCallEvent(name="get_weather", arguments='{"city": "NYC"}')], "It's sunny in NYC."),
        tools=[get_weather],
        middleware=[TelemetryMiddleware(tracer_provider=provider, agent_name="weather", model_name="mock")],
    )
    capture = EventCapture()

    await agent.ask("Weather in NYC?", observers=[capture])

    live = _live_trace(capture)
    spans = readable_spans_to_trace(exporter.get_finished_spans())

    def calls(trace: Trace) -> list[tuple[str, str]]:
        return [(c.name, c.arguments) for c in trace.events_of(ToolCallEvent)]

    assert calls(spans) == calls(live)
    assert calls(spans) == [("get_weather", '{"city": "NYC"}')]
    assert len(spans.events_of(ToolResultEvent)) == len(live.events_of(ToolResultEvent)) == 1
    assert len(spans.events_of(ToolErrorEvent)) == len(live.events_of(ToolErrorEvent)) == 0

    # Prebuilt scorers reach the same verdict on both Traces.
    assert tool_called("get_weather")._fn(trace=spans) == tool_called("get_weather")._fn(trace=live) is True
    assert no_tool_errors()._fn(trace=spans) == no_tool_errors()._fn(trace=live) is True


@pytest.mark.asyncio()
async def test_structured_tool_result_survives_the_span_round_trip(otel_provider) -> None:
    """A tool returning structured data reconstructs with its data intact."""
    exporter, provider = otel_provider

    @tool
    def get_weather(city: str) -> dict:
        return {"city": city, "temp_c": 12}

    agent = Agent(
        "weather",
        config=TestConfig([ToolCallEvent(name="get_weather", arguments='{"city": "Oslo"}')], "12C in Oslo."),
        tools=[get_weather],
        middleware=[TelemetryMiddleware(tracer_provider=provider, agent_name="weather", model_name="mock")],
    )

    await agent.ask("Weather in Oslo?")

    spans = readable_spans_to_trace(exporter.get_finished_spans())

    [result] = spans.events_of(ToolResultEvent)
    # One text part holding the JSON: the shape judge/attribution scorers read.
    assert result.result.parts == [
        IsInstance(TextInput) & HasAttributes(content=IsJson({"city": "Oslo", "temp_c": 12}), metadata={})
    ]


@pytest.mark.asyncio()
async def test_truncated_tool_result_is_flagged_on_the_reconstructed_part(otel_provider) -> None:
    exporter, provider = otel_provider

    @tool
    def dump() -> dict:
        return {"rows": ["x" * 100 for _ in range(50)]}

    agent = Agent(
        "dumper",
        config=TestConfig([ToolCallEvent(name="dump", arguments="{}")], "Done."),
        tools=[dump],
        middleware=[
            TelemetryMiddleware(
                tracer_provider=provider, agent_name="dumper", model_name="mock", max_tool_result_chars=64
            )
        ],
    )

    await agent.ask("Dump")

    [result] = readable_spans_to_trace(exporter.get_finished_spans()).events_of(ToolResultEvent)
    assert result.result.parts == [
        IsInstance(TextInput)
        & HasAttributes(content=IsStr(regex=r"(?s).*\.\.\.\[truncated\]"), metadata={"truncated": True})
    ]


@pytest.mark.asyncio()
async def test_accounting_events_survive_the_span_round_trip(otel_provider) -> None:
    """Every accounting event on the live stream reappears in the span-built Trace.

    This is the round trip ``Trace.tokens`` depends on. If a usage event is
    dropped anywhere between the stream and the reconstruction, the reported
    total silently understates — the failure mode this whole path exists to
    close.
    """
    exporter, provider = otel_provider
    agent = Agent(
        "assistant",
        config=TestConfig(
            ModelResponse(
                message=ModelMessage("Hello there!"),
                usage=Usage(prompt_tokens=11, completion_tokens=4, total_tokens=15),
            )
        ),
        middleware=[TelemetryMiddleware(tracer_provider=provider, agent_name="assistant", model_name="mock")],
    )
    capture = EventCapture()

    await agent.ask("Hi", observers=[capture])

    live = _live_trace(capture)
    spans = readable_spans_to_trace(exporter.get_finished_spans())

    def accounting(trace: Trace) -> list[tuple[str, Usage]]:
        return [(e.kind, e.usage) for e in trace.events_of(UsageEvent)]

    assert accounting(spans) == accounting(live)
    assert accounting(spans) == [("model_call", Usage(prompt_tokens=11, completion_tokens=4, total_tokens=15))]


@pytest.mark.asyncio()
@pytest.mark.parametrize("extended", (pytest.param(300, id="extended-writes"), pytest.param(0, id="measured-zero")))
async def test_extended_cache_writes_survive_the_span_round_trip(otel_provider, extended: int) -> None:
    """A usage reloaded from traces keeps the extended-retention share of cache writes.

    A measured ``0`` stays ``0``: it says the provider reported the breakdown and
    nothing was written with extended retention, which ``None`` would not.
    """
    exporter, provider = otel_provider
    usage = Usage(
        prompt_tokens=11,
        completion_tokens=4,
        total_tokens=15,
        cache_creation_input_tokens=1200,
        cache_creation_extended_input_tokens=extended,
    )
    agent = Agent(
        "assistant",
        config=TestConfig(ModelResponse(ModelMessage("Hello there!"), usage=usage)),
        middleware=[TelemetryMiddleware(tracer_provider=provider, agent_name="assistant", model_name="mock")],
    )

    await agent.ask("Hi")

    trace = readable_spans_to_trace(exporter.get_finished_spans())
    assert [e.usage for e in trace.events_of(UsageEvent)] == [usage]


@pytest.mark.asyncio()
async def test_delegated_spend_survives_the_span_round_trip(otel_provider) -> None:
    """Sub-agent spend is the majority of a delegating agent's bill.

    The worker is deliberately uninstrumented — the rollup on the parent's
    stream is what carries its spend, and the parent's telemetry is what
    records it.
    """
    exporter, provider = otel_provider
    worker = Agent(
        "worker",
        config=TestConfig(
            ModelResponse(
                ModelMessage("researched"),
                usage=Usage(prompt_tokens=900, completion_tokens=90, total_tokens=990),
            )
        ),
    )
    coordinator = Agent(
        "coordinator",
        config=TestConfig(
            [ToolCallEvent(name="task_worker", arguments='{"objective": "research X"}')],
            ModelResponse(ModelMessage("done"), usage=Usage(prompt_tokens=100, completion_tokens=10, total_tokens=110)),
        ),
        tools=[worker.as_tool(description="Delegate research")],
        middleware=[TelemetryMiddleware(tracer_provider=provider, agent_name="coordinator", model_name="mock")],
    )
    capture = EventCapture()

    await coordinator.ask("Tell me about X", observers=[capture])

    live = _live_trace(capture)
    spans = readable_spans_to_trace(exporter.get_finished_spans())

    def by_kind(trace: Trace) -> dict[str, int]:
        return {
            kind: int(usage.total_tokens or 0) for kind, usage in UsageReport.from_events(trace.events).by_kind.items()
        }

    assert by_kind(spans) == by_kind(live)
    assert by_kind(spans) == {"model_call": 1100}

    # The number a user reads. Before this path existed the span-built Trace
    # reported 110 of the 1100 actually spent — the worker's share was invisible.
    assert spans.tokens == live.tokens
    assert spans.tokens == TokenUsage(input=1000, output=100)
    assert spans.tokens.total == 1100


@pytest.mark.asyncio()
async def test_public_bridge_reconstructs_a_tool_run_end_to_end(otel_provider) -> None:
    exporter, provider = otel_provider

    @tool
    def lookup_order(order_id: str) -> str:
        return f"Order {order_id} shipped"

    agent = Agent(
        "support",
        config=TestConfig([ToolCallEvent(name="lookup_order", arguments='{"order_id": "A-42"}')], "It shipped."),
        tools=[lookup_order],
        middleware=[
            TelemetryMiddleware(
                tracer_provider=provider,
                agent_name="support",
                model_name="mock",
                capture_content=True,
            )
        ],
    )

    await agent.ask("Where is order A-42?")

    trace = readable_spans_to_trace(exporter.get_finished_spans())

    calls = trace.events_of(ToolCallEvent)
    assert [(c.name, c.arguments) for c in calls] == [("lookup_order", '{"order_id": "A-42"}')]

    results = trace.events_of(ToolResultEvent)
    assert len(results) == 1
    assert results[0].name == "lookup_order"
    assert "A-42 shipped" in str(results[0].result)
    assert len(trace.events_of(ToolErrorEvent)) == 0
