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

import asyncio
import gc

import pytest
from dirty_equals import HasAttributes, IsInstance, IsJson, IsPartialDict, IsStr

pytest.importorskip("opentelemetry.sdk")

from opentelemetry.propagate import inject
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ag2 import Agent, Context, MemoryStream, observer
from ag2.eval import (
    DirectoryTraceSource,
    Feedback,
    InMemoryTraceSource,
    Task,
    TraceRef,
    evaluate_traces,
    readable_spans_to_trace,
    run_agent,
    scorer,
)
from ag2.eval.runtime._capture import EventCapture
from ag2.eval.scorers import (
    agent_judge,
    failure_attribution,
    human_pairwise,
    no_subagent_failures,
    no_tool_errors,
    pairwise_judge,
    tool_called,
)
from ag2.eval.sources import readable_span_to_data
from ag2.eval.sources.trace_source import save_trace
from ag2.eval.trace import TokenUsage, Trace
from ag2.events import (
    ChildEvent,
    DataInput,
    HaltEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ObserverCompleted,
    ObserverStarted,
    TaskCancelled,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolResult,
    ToolResultEvent,
    Usage,
    UsageEvent,
)
from ag2.middleware import ConditionalMiddleware, HistoryLimiter
from ag2.middleware.builtin.telemetry import TelemetryMiddleware
from ag2.observers import Observer
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import tool
from ag2.tools.final import ClientTool
from ag2.usage import UsageReport
from test._helpers import single_text_input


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


def _local_provider() -> tuple[InMemorySpanExporter, TracerProvider]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter, provider


@pytest.fixture()
def otel_provider() -> tuple[InMemorySpanExporter, TracerProvider]:
    return _local_provider()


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
    recorded = exporter.get_finished_spans()
    spans = readable_spans_to_trace(recorded)

    assert sum(span.to_json().count("Hello there!") for span in recorded) == 1
    assert len(spans.events_of(ModelResponse)) == len(live.events_of(ModelResponse)) == 1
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


@tool
def cache() -> ToolResult:
    return ToolResult("cached answer", final=True)


@scorer
def recorded_answer(outputs: dict) -> Feedback:
    return Feedback(key="answer", detail=outputs)


@tool
def finish() -> ToolResult:
    return ToolResult(DataInput({"answer": 42}), final=True)


@tool
def empty() -> ToolResult:
    return ToolResult("", final=True)


@tool
def lookup() -> str:
    return "intermediate tool result"


@pytest.mark.asyncio
class TestFinalToolReplay:
    @pytest.mark.parametrize("batch", [["finish"], ["finish", "lookup", "cache"]])
    async def test_selected_answer_survives_disk_replay(self, otel_provider, tmp_path, batch: list[str]) -> None:
        exporter, provider = otel_provider
        response = ModelResponse(
            ModelMessage("intermediate plan"),
            tool_calls=ToolCallsEvent([ToolCallEvent(name) for name in batch]),
            usage=Usage(prompt_tokens=7, completion_tokens=3),
        )
        config = TrackingConfig(TestConfig(response))
        agent = Agent(
            "assistant",
            tools=[finish, lookup, cache],
            config=config,
            middleware=[TelemetryMiddleware(tracer_provider=provider)],
        )
        reply = await agent.ask("Go")
        assert reply.body == '{"answer":42}'
        *_, final = await reply.history.where(ModelResponse).all()
        assert final.final_tool_call_id == response.tool_calls.calls[0].id
        assert len(config.calls) == 1
        save_trace(tmp_path, "case", [readable_span_to_data(s) for s in exporter.get_finished_spans()])
        run = await evaluate_traces(DirectoryTraceSource(tmp_path), scorers=[recorded_answer], store_dir=None)
        [task] = run.tasks
        [answer] = task.feedback
        assert answer.detail == {"body": reply.body, "content": {"answer": 42}}
        assert task.trace.has_final_answer
        assert len(task.trace.events_of(ModelResponse)) == 1
        assert task.trace.tokens == TokenUsage(input=7, output=3)

    @pytest.mark.parametrize("name", ["empty", "lookup", "pick_file"])
    async def test_intermediate_text_is_not_an_answer(self, name: str) -> None:
        client = ClientTool(schema={"function": {"name": "pick_file", "description": "Pick", "parameters": {}}})
        response = ModelResponse(ModelMessage("checking"), tool_calls=ToolCallsEvent([ToolCallEvent(name)]))
        agent = Agent("assistant", tools=[empty, lookup, client], config=TestConfig(response, ModelResponse(None)))
        run = await run_agent("Go", agent=agent, scorers=[recorded_answer, failure_attribution()], store_dir=None)
        [task] = run.tasks
        answer, failure = task.feedback
        assert not task.trace.has_final_answer
        assert answer.detail == {}
        assert failure.value == "no_answer"

    @pytest.mark.parametrize("missing", [[], [ModelResponse(ModelMessage(""))]])
    async def test_judges_distinguish_uncaptured_from_missing_answers(
        self, otel_provider, missing: list[ModelResponse]
    ) -> None:
        exporter, provider = otel_provider
        agent = Agent(
            "assistant",
            tools=[cache],
            config=TestConfig(ToolCallEvent("cache")),
            middleware=[TelemetryMiddleware(tracer_provider=provider, capture_content=False)],
        )
        await agent.ask("Go")
        hidden = readable_spans_to_trace(exporter.get_finished_spans())
        source = InMemoryTraceSource([(TraceRef("case"), hidden)])
        judge = TrackingConfig(TestConfig('{"score":0,"reasoning":"unknown"}'))
        attribution = TrackingConfig(
            TestConfig('{"failed":false,"error_mode":"none","decisive_step":-1,"reasoning":"ok"}')
        )
        await evaluate_traces(
            source,
            scorers=[agent_judge(judge, key="quality", criterion="accuracy"), failure_attribution(attribution)],
            store_dir=None,
        )
        pair = TrackingConfig(TestConfig('{"preferred":"tie","reasoning":"unknown"}'))
        shown: list[str] = []

        def ask(task: Task, first: str, second: str) -> str:
            shown.extend([first, second])
            return "tie"

        for comparator in (
            human_pairwise(key="human", ask=ask),
            pairwise_judge(pair, criterion="accuracy", key="pair", swap=False),
        ):
            await comparator.compare(
                task=Task(inputs={}),
                trace_a=hidden,
                trace_b=Trace(events=missing, exception=None, duration_ms=0),
                reference_outputs=None,
            )
        assert sorted(shown) == ["(no answer)", "(not captured)"]
        for config in (judge, attribution, pair):
            [call] = config.calls
            prompt = single_text_input(call)
            assert "(not captured)" in prompt.content
            assert "cached answer" not in prompt.content

    @pytest.mark.parametrize("second", ["updated", RuntimeError("crash")])
    async def test_last_turn_under_one_request_supersedes_a_final_tool(
        self, otel_provider, second: str | Exception
    ) -> None:
        exporter, provider = otel_provider
        agent = Agent(
            "assistant",
            tools=[cache],
            config=TestConfig(ToolCallEvent("cache"), second),
            middleware=[TelemetryMiddleware(tracer_provider=provider)],
        )
        with provider.get_tracer("app").start_as_current_span("HTTP request"):
            reply = await agent.ask("Go")
            if isinstance(second, Exception):
                with pytest.raises(RuntimeError, match="crash"):
                    await reply.ask("Continue")
            else:
                await reply.ask("Continue")
        trace = readable_spans_to_trace(exporter.get_finished_spans())
        source = InMemoryTraceSource([(TraceRef("case"), trace)])
        run = await evaluate_traces(source, scorers=[recorded_answer, failure_attribution()], store_dir=None)
        [task] = run.tasks
        answer, failure = task.feedback
        if isinstance(second, Exception):
            assert failure.value == "crash"
            assert answer.detail == {}
        else:
            assert failure.value == "none"
            assert answer.detail == {"body": "updated", "content": "updated"}

    async def test_successful_retry_does_not_inherit_first_turn_crash(self, otel_provider) -> None:
        exporter, provider = otel_provider
        # The remote envelope is not part of this service's export.
        dependencies = {"ag2.otel.traceparent": "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01"}
        middleware = [TelemetryMiddleware(tracer_provider=provider)]
        first = Agent("parent", config=TestConfig(RuntimeError("outage")), middleware=middleware)
        retry = Agent("parent", config=TestConfig("updated answer"), middleware=middleware)
        with pytest.raises(RuntimeError, match="outage"):
            await first.ask("Go", dependencies=dependencies)
        await retry.ask("Go", dependencies=dependencies)

        trace = readable_spans_to_trace(exporter.get_finished_spans())
        source = InMemoryTraceSource([(TraceRef("case"), trace)])
        run = await evaluate_traces(source, scorers=[recorded_answer, failure_attribution()], store_dir=None)
        [task] = run.tasks
        answer, failure = task.feedback
        assert answer.detail == {"body": "updated answer", "content": "updated answer"}
        assert failure.value == "none"
        assert trace.exception is None

    async def test_uncaptured_final_tool_does_not_grade_the_plan(self, otel_provider) -> None:
        exporter, provider = otel_provider
        telemetry = TelemetryMiddleware(tracer_provider=provider, max_tool_result_chars=0)
        plan = ModelResponse(ModelMessage("checking cache"), tool_calls=ToolCallsEvent([ToolCallEvent("cache")]))
        agent = Agent(
            "assistant",
            tools=[cache],
            config=TestConfig(plan),
            middleware=[ConditionalMiddleware(telemetry, ModelRequest)],
        )
        reply = await agent.ask("Go")
        assert reply.body == "cached answer"
        trace = readable_spans_to_trace(exporter.get_finished_spans())
        source = InMemoryTraceSource([(TraceRef("case"), trace)])
        run = await evaluate_traces(source, scorers=[recorded_answer], store_dir=None)
        [task] = run.tasks
        [answer] = task.feedback
        assert trace.has_final_answer
        assert answer.detail == {}

    @pytest.mark.parametrize("with_calls", [False, True])
    async def test_forced_model_reply_is_not_a_final_tool(self, otel_provider, with_calls: bool) -> None:
        exporter, provider = otel_provider
        text = "partial model answer longer than the tool limit"
        response = ModelResponse(
            ModelMessage(text),
            response_force=True,
            finish_reason="incomplete",
            tool_calls=ToolCallsEvent([ToolCallEvent("cache")] if with_calls else []),
        )
        agent = Agent(
            "assistant",
            config=TestConfig(response),
            middleware=[TelemetryMiddleware(tracer_provider=provider, max_tool_result_chars=20)],
        )
        await agent.ask("Go")
        spans = exporter.get_finished_spans()
        source = InMemoryTraceSource([(TraceRef("case"), readable_spans_to_trace(spans))])
        run = await evaluate_traces(source, scorers=[recorded_answer], store_dir=None)
        [task] = run.tasks
        [answer] = task.feedback
        assert answer.detail == {"body": text, "content": text}
        assert sum(span.to_json().count(text) for span in spans) == 1

    @pytest.mark.parametrize(("limit", "expected"), [(20, "abcdef...[truncated]"), (0, None)])
    async def test_final_reply_respects_tool_capture_limit(
        self, otel_provider, limit: int, expected: str | None
    ) -> None:
        exporter, provider = otel_provider

        @tool
        def large() -> ToolResult:
            return ToolResult("abcdef" + "private" * 10, final=True)

        agent = Agent(
            "assistant",
            tools=[large],
            config=TestConfig(ToolCallEvent("large"), "done"),
            middleware=[HistoryLimiter(3), TelemetryMiddleware(tracer_provider=provider, max_tool_result_chars=limit)],
        )
        reply = await agent.ask("Go")
        assert reply.body == "abcdef" + "private" * 10
        spans = exporter.get_finished_spans()
        assert all("private" not in span.to_json() for span in spans)
        source = InMemoryTraceSource([(TraceRef("case"), readable_spans_to_trace(spans))])
        run = await evaluate_traces(source, scorers=[recorded_answer], store_dir=None)
        [task] = run.tasks
        [answer] = task.feedback
        assert task.trace.has_final_answer
        assert answer.detail == ({"body": expected, "content": expected} if expected else {})
        [result] = task.trace.events_of(ToolResultEvent)
        assert result.result.parts == [TextInput(expected or "", metadata={"truncated": True})]
        await reply.ask("Continue")
        assert all("private" not in span.to_json() for span in exporter.get_finished_spans())


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_failure", [False, True], ids=["direct", "recovery"])
async def test_run_agent_with_application_telemetry(otel_provider, worker_failure: bool) -> None:
    exporter, provider = otel_provider
    reply = ModelResponse(ModelMessage("real answer"), usage=Usage(prompt_tokens=7, completion_tokens=3))
    worker = Agent(
        "worker",
        config=TestConfig(RuntimeError("429")),
        middleware=[TelemetryMiddleware(tracer_provider=provider)],
    )
    call = ToolCallEvent("task_worker", arguments='{"objective":"try"}')
    config = TrackingConfig(TestConfig(call, reply) if worker_failure else TestConfig(reply))
    agent = Agent(
        "parent",
        config=config,
        tools=[worker.as_tool(description="Research")] if worker_failure else [],
        middleware=[TelemetryMiddleware(tracer_provider=provider)],
    )
    judge = TrackingConfig(TestConfig('{"failed":false,"error_mode":"none","decisive_step":-1,"reasoning":"ok"}'))
    run = await run_agent(
        "go",
        agent=agent,
        scorers=[recorded_answer, no_subagent_failures(), failure_attribution(judge)],
        store_dir=None,
    )

    [task] = run.tasks
    answer, workers, failure = task.feedback
    assert task.trace.has_final_answer
    assert answer.detail == {"body": "real answer", "content": "real answer"}
    assert workers.score is (not worker_failure)
    assert failure.value == "none"
    [judge_call] = judge.calls
    assert "## Final answer\nreal answer\n\n" in single_text_input(judge_call).content
    assert len(config.calls) == (2 if worker_failure else 1)
    assert task.trace.tokens == TokenUsage(input=7, output=3)

    # The application's exporter should also be independently replayable.
    trace = readable_spans_to_trace(exporter.get_finished_spans())
    assert trace.exception is None
    source = InMemoryTraceSource([(TraceRef("app"), trace)])
    replay = await evaluate_traces(source, scorers=[recorded_answer], store_dir=None)
    [app_task] = replay.tasks
    [app_answer] = app_task.feedback
    assert app_answer.detail == answer.detail


class FailingUsageProcessor(SpanProcessor):
    def on_end(self, span: ReadableSpan) -> None:
        if span.name.startswith("record_usage "):
            raise RuntimeError("export failed")


@observer(ObserverStarted)
async def spend_at_start(event: ObserverStarted, ctx: Context) -> None:
    await ctx.send(UsageEvent(Usage(prompt_tokens=3)))


@observer(UsageEvent)
async def yield_during_accounting(event: UsageEvent) -> None:
    await asyncio.sleep(0)


@observer(UsageEvent)
async def halt_on_worker_budget(event: UsageEvent) -> None:
    if event.agent_name == "worker" and event.usage.prompt_tokens == 7:
        await event.origin.send(HaltEvent(reason="budget", source="test"))


@observer(UsageEvent)
async def synchronize_spend(event: UsageEvent, ctx: Context) -> None:
    if event.usage.prompt_tokens == 7:
        await ctx.dependencies["barrier"].wait()


@observer(UsageEvent)
async def halt_via_gather(event: UsageEvent) -> None:
    if event.agent_name == "worker" and event.usage.prompt_tokens == 7:
        await asyncio.gather(event.origin.send(HaltEvent(reason="budget", source="test")))


@observer(UsageEvent)
async def block_accounting(event: UsageEvent, ctx: Context) -> None:
    ctx.dependencies["blocked"].set()
    await asyncio.Event().wait()


@observer(UsageEvent)
async def fail_during_accounting(event: UsageEvent) -> None:
    if event.usage.prompt_tokens == 7:
        raise RuntimeError("observer failed")


@tool
async def spend(ctx: Context) -> str:
    try:
        await ctx.send(UsageEvent(Usage(prompt_tokens=7)))
    finally:
        if ctx.tool_call_id == "slow":
            await asyncio.sleep(0.01)
        ctx.dependencies["cleaned"].append(ctx.tool_call_id)
    return "done"


@observer(ObserverCompleted)
async def spend_on_cleanup(event: ObserverCompleted, ctx: Context) -> None:
    await ctx.send(UsageEvent(Usage(prompt_tokens=7)))


@observer(UsageEvent)
async def spend_during_accounting(event: UsageEvent, ctx: Context) -> None:
    if event.usage.prompt_tokens == 3:
        await ctx.send(UsageEvent(Usage(prompt_tokens=7)))


@pytest.mark.asyncio
class TestStackedTelemetry:
    async def test_usage_before_telemetry_starts_reaches_both_exporters(self, otel_provider) -> None:
        app, provider = otel_provider
        child, other = _local_provider()
        worker = Agent(
            "worker",
            config=TestConfig("done"),
            observers=[spend_at_start],
            middleware=[TelemetryMiddleware(tracer_provider=other)],
        )
        parent = Agent(
            "lead",
            config=TestConfig(ToolCallEvent("task_worker", arguments='{"objective":"try"}'), "ok"),
            tools=[worker.as_tool(description="Research")],
            middleware=[TelemetryMiddleware(tracer_provider=provider)],
        )
        reply = await parent.ask("Go")
        [record] = await reply.history.where(UsageEvent).all()
        for exporter in (app, child):
            trace = readable_spans_to_trace(exporter.get_finished_spans())
            assert [e.event_id for e in trace.events_of(UsageEvent)] == [record.event_id]

    async def test_failing_usage_processor_does_not_prevent_other_exports_or_persistence(self, otel_provider) -> None:
        app, provider = otel_provider
        broken = TracerProvider()
        broken.add_span_processor(FailingUsageProcessor())
        agent = Agent(
            "worker",
            config=TestConfig(UsageEvent(Usage(prompt_tokens=7)), "ok"),
            middleware=[TelemetryMiddleware(tracer_provider=broken), TelemetryMiddleware(tracer_provider=provider)],
        )
        reply = await agent.ask("Go")
        [record] = await reply.history.where(UsageEvent).all()
        trace = readable_spans_to_trace(app.get_finished_spans())
        assert [e.event_id for e in trace.events_of(UsageEvent)] == [record.event_id]

    async def test_external_cancel_interrupts_delivery_without_leaking_usage(self, otel_provider) -> None:
        app, provider = otel_provider
        child, other = _local_provider()
        worker_stream, parent_stream = MemoryStream(), MemoryStream()
        worker = Agent(
            "worker",
            config=TestConfig(UsageEvent(Usage(prompt_tokens=7)), "unreachable"),
            middleware=[TelemetryMiddleware(tracer_provider=other)],
        )
        parent = Agent(
            "lead",
            config=TestConfig(ToolCallEvent("task_worker", arguments='{"objective":"try"}'), "unreachable"),
            tools=[worker.as_tool(description="Research", stream=worker_stream)],
            middleware=[TelemetryMiddleware(tracer_provider=provider)],
            observers=[halt_on_worker_budget, block_accounting],
        )
        blocked = asyncio.Event()
        async with asyncio.timeout(3):
            turn = asyncio.create_task(parent.ask("Go", stream=parent_stream, dependencies={"blocked": blocked}))
            await blocked.wait()
            turn.cancel()
            with pytest.raises(asyncio.CancelledError):
                await turn
        for stream, exporter in ((worker_stream, child), (parent_stream, app)):
            [record] = await stream.history.where(UsageEvent).all()
            plain = Agent("other", config=TestConfig(UsageEvent(Usage(prompt_tokens=5)), "ok"))
            await plain.ask("Again", stream=stream)
            trace = readable_spans_to_trace(exporter.get_finished_spans())
            assert trace.tokens == TokenUsage(input=7, output=0)
            assert [e.event_id for e in trace.events_of(UsageEvent)] == [record.event_id]

    @pytest.mark.parametrize(
        ("source", "worker_observers", "parent_observers"),
        [
            pytest.param("model", [yield_during_accounting], [halt_on_worker_budget], id="model"),
            pytest.param("tool", [yield_during_accounting], [halt_on_worker_budget], id="tool"),
            pytest.param("observer", [spend_on_cleanup], [halt_on_worker_budget], id="cleanup"),
            pytest.param("observer", [spend_during_accounting], [halt_on_worker_budget], id="nested"),
            pytest.param("parallel", [synchronize_spend], [halt_on_worker_budget], id="parallel"),
            pytest.param("parallel", [], [halt_on_worker_budget, synchronize_spend], id="parent_barrier"),
            pytest.param("model", [yield_during_accounting], [halt_via_gather], id="gather"),
            pytest.param("tool", [fail_during_accounting], [halt_on_worker_budget], id="error"),
        ],
    )
    async def test_inline_halt_keeps_the_triggering_usage_in_both_exports(
        self, otel_provider, source: str, worker_observers: list[Observer], parent_observers: list[Observer]
    ) -> None:
        app, provider = otel_provider
        child, other = _local_provider()
        initial = UsageEvent(Usage(prompt_tokens=3))
        calls = [ToolCallEvent("spend", id="slow")] if source in ("tool", "parallel") else []
        if source == "parallel":
            calls.append(ToolCallEvent("spend", id="fast"))
        if calls:
            config = TestConfig(initial, calls, "done", raise_tool_errors=False)
        elif source == "model":
            config = TestConfig(initial, UsageEvent(Usage(prompt_tokens=7)), "done")
        else:
            config = TestConfig(initial, "done")
        worker = Agent(
            "worker",
            config=config,
            tools=[spend],
            middleware=[TelemetryMiddleware(tracer_provider=other)],
            observers=worker_observers,
        )
        parent = Agent(
            "lead",
            config=TestConfig(ToolCallEvent("task_worker", arguments='{"objective":"try"}'), "stopped"),
            tools=[worker.as_tool(description="Research")],
            middleware=[TelemetryMiddleware(tracer_provider=provider)],
            observers=parent_observers,
        )
        cleaned: list[str] = []
        async with asyncio.timeout(3):
            reply = await parent.ask("Go", dependencies={"barrier": asyncio.Barrier(2), "cleaned": cleaned})
        assert sorted(cleaned) == sorted(call.id for call in calls)
        [cancelled] = await reply.history.where(TaskCancelled).all()
        assert cancelled.reason == "budget"
        parent_trace = readable_spans_to_trace(app.get_finished_spans())
        child_trace = readable_spans_to_trace(child.get_finished_spans())
        expected = TokenUsage(input=17 if source == "parallel" else 10, output=0)
        assert parent_trace.tokens == expected
        assert child_trace.tokens == expected
        history_ids = {e.event_id for e in await reply.history.where(UsageEvent).all()}
        for trace in (parent_trace, child_trace):
            assert {e.event_id for e in trace.events_of(UsageEvent)} == history_ids

    @pytest.mark.parametrize("capture", [True, False])
    @pytest.mark.parametrize("failed", [True, False])
    async def test_split_exporters_keep_worker_private(self, otel_provider, capture: bool, failed: bool) -> None:
        app, provider = otel_provider
        exporter, other = _local_provider()
        worker = Agent(
            "worker",
            config=TestConfig(RuntimeError("429") if failed else "PRIVATE"),
            middleware=[TelemetryMiddleware(tracer_provider=other)],
        )
        parent = Agent(
            "lead",
            config=TestConfig(ToolCallEvent("custom", arguments='{"objective":"try"}'), ToolCallEvent("cache")),
            tools=[worker.as_tool(description="Research", name="custom"), cache],
            middleware=[TelemetryMiddleware(tracer_provider=provider)],
        )
        reply = await parent.ask("Go", middleware=[TelemetryMiddleware(tracer_provider=other, capture_content=capture)])
        assert reply.body == "cached answer"
        application = readable_spans_to_trace(app.get_finished_spans())
        replay = readable_spans_to_trace(exporter.get_finished_spans())
        verdict = '{"failed":false,"error_mode":"none","decisive_step":-1,"reasoning":"ok"}'
        for trace, visible in ((application, True), (replay, capture)):
            judge = TrackingConfig(TestConfig(verdict))
            run = await evaluate_traces(
                InMemoryTraceSource([(TraceRef("case"), trace)]),
                scorers=[recorded_answer, no_tool_errors(), no_subagent_failures(), failure_attribution(judge)],
                store_dir=None,
            )
            [task] = run.tasks
            answer, tools, workers, failure = task.feedback
            assert trace.exception is None
            assert trace.has_final_answer
            assert answer.detail == ({"body": reply.body, "content": reply.body} if visible else {})
            assert (tools.score, workers.score, failure.value) == (True, not failed, "none")
            [call] = judge.calls
            prompt = single_text_input(call).content
            expected = "cached answer" if visible else "(not captured)"
            assert f"## Final answer\n{expected}\n\n" in prompt
            assert "PRIVATE" not in prompt

    async def test_tool_only_worker_keeps_nested_failure_out_of_parent_evaluation(self, otel_provider) -> None:
        app, provider = otel_provider
        replay, other = _local_provider()
        telemetry = [TelemetryMiddleware(tracer_provider=provider), TelemetryMiddleware(tracer_provider=other)]
        leaf = Agent(
            "leaf", config=TestConfig(UsageEvent(Usage(prompt_tokens=3), kind="model_call"), RuntimeError("429"))
        )
        worker = Agent(
            "worker",
            config=TestConfig(ToolCallEvent("task_leaf", arguments='{"objective":"PRIVATE"}'), "recovered"),
            tools=[leaf.as_tool(description="Research")],
            middleware=[ConditionalMiddleware(m, ToolCallEvent) for m in telemetry],
        )
        parent = Agent(
            "lead",
            config=TestConfig(ToolCallEvent("task_worker", arguments='{"objective":"try"}'), "public"),
            tools=[worker.as_tool(description="Research")],
            middleware=telemetry,
        )
        await parent.ask("Go")
        for exporter in (app, replay):
            trace = readable_spans_to_trace(exporter.get_finished_spans())
            assert trace.events_of(ToolCallEvent, name="task_leaf")
            assert trace.tokens.total == 3
            judge = TrackingConfig(
                TestConfig('{"failed":false,"error_mode":"none","decisive_step":-1,"reasoning":"ok"}')
            )
            run = await evaluate_traces(
                InMemoryTraceSource([(TraceRef("case"), trace)]),
                scorers=[
                    recorded_answer,
                    no_subagent_failures(),
                    failure_attribution(),
                    failure_attribution(judge, key="judge"),
                ],
                store_dir=None,
            )
            [task] = run.tasks
            answer, workers, failure, _ = task.feedback
            assert answer.detail == {"body": "public", "content": "public"}
            assert (workers.score, failure.value) == (True, "none")
            [call] = judge.calls
            prompt = single_text_input(call).content
            assert "sub-agent 'worker' completed" in prompt
            assert "PRIVATE" not in prompt and "task_leaf" not in prompt and "429" not in prompt

    async def test_run_agent_export_can_skip_an_intermediate_worker(self, otel_provider) -> None:
        _, provider = otel_provider
        exporter, other = _local_provider()
        leaf = Agent("leaf", config=TestConfig("PRIVATE"), middleware=[TelemetryMiddleware(tracer_provider=other)])
        worker = Agent(
            "worker",
            config=TestConfig(ToolCallEvent("task_leaf", arguments='{"objective":"try"}'), "worker reply"),
            tools=[leaf.as_tool(description="Research")],
            middleware=[TelemetryMiddleware(tracer_provider=provider)],
        )
        parent = Agent(
            "lead",
            config=TestConfig(ToolCallEvent("task_worker", arguments='{"objective":"try"}'), "parent reply"),
            tools=[worker.as_tool(description="Research")],
            middleware=[TelemetryMiddleware(tracer_provider=provider)],
        )
        await run_agent("Go", agent=parent, span_processors=[SimpleSpanProcessor(exporter)], store_dir=None)
        trace = readable_spans_to_trace(exporter.get_finished_spans())
        judge = TrackingConfig(TestConfig('{"failed":false,"error_mode":"none","decisive_step":-1,"reasoning":"ok"}'))
        await evaluate_traces(
            InMemoryTraceSource([(TraceRef("case"), trace)]), scorers=[failure_attribution(judge)], store_dir=None
        )
        [call] = judge.calls
        prompt = single_text_input(call).content
        assert "## Final answer\nparent reply\n\n" in prompt
        assert "PRIVATE" not in prompt

    @pytest.mark.parametrize("failed", [False, True])
    async def test_completed_trace_ignores_later_usage_on_worker_stream(self, otel_provider, failed: bool) -> None:
        app, provider = otel_provider
        replay, other = _local_provider()
        telemetry = [TelemetryMiddleware(tracer_provider=provider), TelemetryMiddleware(tracer_provider=other)]
        stream = MemoryStream()
        worker = Agent(
            "worker",
            config=TestConfig(
                UsageEvent(Usage(prompt_tokens=3), kind="model_call"), RuntimeError("429") if failed else "ok"
            ),
            middleware=telemetry,
        )
        parent = Agent(
            "lead",
            config=TestConfig(
                UsageEvent(Usage(prompt_tokens=7), kind="model_call"),
                ToolCallEvent("task_worker", arguments='{"objective":"try"}'),
                "ok",
            ),
            tools=[worker.as_tool(description="Research", stream=stream)],
            middleware=telemetry,
        )
        reply = await parent.ask("Go")
        gc.collect()
        for exporter in (app, replay):
            assert readable_spans_to_trace(exporter.get_finished_spans()).tokens.total == 10

        plain = Agent("other", config=TestConfig(UsageEvent(Usage(prompt_tokens=5), kind="model_call"), "done"))
        await plain.ask("Other", stream=stream)

        assert reply.body == "ok"
        source_ids = {e.event_id for e in await reply.history.get_events() if isinstance(e, UsageEvent)}
        assert len(source_ids) == 2
        for exporter in (app, replay):
            trace = readable_spans_to_trace(exporter.get_finished_spans())
            assert trace.tokens.total == 10
            assert {e.event_id for e in trace.events_of(UsageEvent)} == source_ids

    @pytest.mark.parametrize("instrument_worker", [False, True])
    async def test_run_agent_preserves_source_usage_in_both_exports(
        self, otel_provider, instrument_worker: bool
    ) -> None:
        app, provider = otel_provider
        evaluation = InMemorySpanExporter()
        worker = Agent(
            "worker",
            config=TestConfig(
                UsageEvent(Usage(prompt_tokens=2, completion_tokens=1), kind="model_call"), RuntimeError("429")
            ),
            middleware=[TelemetryMiddleware(tracer_provider=provider)] if instrument_worker else [],
        )
        call = ToolCallEvent("custom", arguments='{"objective":"try"}')
        response = ModelResponse(tool_calls=ToolCallsEvent([call]), usage=Usage(prompt_tokens=5, completion_tokens=2))
        parent = Agent(
            "lead",
            config=TestConfig(response, ToolCallEvent("cache")),
            tools=[worker.as_tool(description="Research", name="custom"), cache],
            middleware=[TelemetryMiddleware(tracer_provider=provider)],
        )
        run = await run_agent("Go", agent=parent, span_processors=[SimpleSpanProcessor(evaluation)], store_dir=None)
        [task] = run.tasks
        assert task.trace.tokens == TokenUsage(input=7, output=3)
        source_ids = {event.event_id for event in task.trace.events_of(UsageEvent)}
        assert len(source_ids) == 2
        for exporter in (app, evaluation):
            trace = readable_spans_to_trace(exporter.get_finished_spans())
            assert trace.tokens == task.trace.tokens
            assert {event.event_id for event in trace.events_of(UsageEvent)} == source_ids


@pytest.mark.asyncio
class TestDelegationReplay:
    @pytest.mark.parametrize("failed", [False, True])
    async def test_missing_outer_span_does_not_promote_worker(self, otel_provider, failed: bool) -> None:
        exporter, provider = otel_provider
        worker = Agent(
            "worker",
            config=TestConfig(RuntimeError("429") if failed else "PRIVATE"),
            middleware=[TelemetryMiddleware(tracer_provider=provider, agent_name="worker")],
        )
        parent = Agent(
            "lead",
            config=TestConfig(ToolCallEvent("task_worker", arguments='{"objective":"try"}'), "public"),
            tools=[worker.as_tool(description="Research")],
            middleware=[TelemetryMiddleware(tracer_provider=provider, agent_name="lead")],
        )
        await parent.ask("Go")
        spans = [s for s in exporter.get_finished_spans() if s.name != "invoke_agent lead"]
        trace = readable_spans_to_trace(spans)
        judge = TrackingConfig(TestConfig('{"failed":false,"error_mode":"none","decisive_step":-1,"reasoning":"ok"}'))
        run = await evaluate_traces(
            InMemoryTraceSource([(TraceRef("case"), trace)]),
            scorers=[recorded_answer, no_subagent_failures(), failure_attribution(judge)],
            store_dir=None,
        )
        [task] = run.tasks
        answer, workers, failure = task.feedback
        assert trace.exception is None
        assert answer.detail == {"body": "public", "content": "public"}
        assert workers.score is not failed
        assert failure.value == "none"
        [call] = judge.calls
        assert "PRIVATE" not in single_text_input(call).content

    @pytest.mark.parametrize("earlier_answer", [False, True])
    async def test_tool_only_validation_error_is_not_a_crash(self, otel_provider, earlier_answer: bool) -> None:
        exporter, provider = otel_provider
        worker = Agent("worker", config=TestConfig("unreachable"))
        telemetry = TelemetryMiddleware(tracer_provider=provider)
        parent = Agent(
            "lead",
            config=TestConfig(ToolCallEvent("custom"), ModelResponse(None), raise_tool_errors=False),
            tools=[worker.as_tool(description="Research", name="custom")],
            middleware=[ConditionalMiddleware(telemetry, ToolCallEvent)],
        )
        envelope = {"ag2.otel.traceparent": "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01"}
        if earlier_answer:
            earlier = Agent("lead", config=TestConfig("prior answer"), middleware=[telemetry])
            await earlier.ask("Previous turn", dependencies=envelope)
        await parent.ask("Go", dependencies=envelope if earlier_answer else {})
        trace = readable_spans_to_trace(exporter.get_finished_spans())
        run = await evaluate_traces(
            InMemoryTraceSource([(TraceRef("case"), trace)]),
            scorers=[no_tool_errors(), no_subagent_failures(), failure_attribution()],
            store_dir=None,
        )
        [task] = run.tasks
        tools, workers, failure = task.feedback
        assert (tools.score, workers.score, failure.value) == (False, True, "tool_failure")
        assert trace.exception is None

    @pytest.mark.parametrize("remote", [False, True])
    @pytest.mark.parametrize("failed", [False, True])
    async def test_tool_only_parent_does_not_grade_the_worker(self, otel_provider, failed: bool, remote: bool) -> None:
        exporter, provider = otel_provider
        telemetry = TelemetryMiddleware(tracer_provider=provider)
        worker = Agent(
            "worker", config=TestConfig(RuntimeError("429") if failed else "PRIVATE"), middleware=[telemetry]
        )
        parent = Agent(
            "lead",
            config=TestConfig(ToolCallEvent("task_worker", arguments='{"objective":"try"}'), ModelResponse(None)),
            tools=[worker.as_tool(description="Research")],
            middleware=[ConditionalMiddleware(telemetry, ToolCallEvent)],
        )
        envelope = {"ag2.otel.traceparent": "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01"}
        reply = await parent.ask("Go", dependencies=envelope if remote else {})
        assert reply.body is None
        spans = exporter.get_finished_spans()
        trace = readable_spans_to_trace(spans)
        run = await evaluate_traces(
            InMemoryTraceSource([(TraceRef("case"), trace)]),
            scorers=[recorded_answer, no_subagent_failures(), failure_attribution()],
            store_dir=None,
        )
        [task] = run.tasks
        answer, workers, failure = task.feedback
        assert trace.exception is None
        assert answer.detail == {}
        assert workers.score is not failed
        assert failure.value == ("subagent_failure" if failed else "no_answer")
        assert any(isinstance(event, ChildEvent) for event in trace.events)

        if remote:
            assert {s.context.trace_id for s in spans} == {0x0123456789ABCDEF0123456789ABCDEF}

        # A separate worker export may not include even the caller's tool span.
        worker_spans = [s for s in exporter.get_finished_spans() if not s.name.startswith("execute_tool ")]
        partial = readable_spans_to_trace(worker_spans)
        assert partial.exception is None
        assert not partial.has_final_answer
        assert any(isinstance(event, ChildEvent) for event in partial.events)

    async def test_envelope_parents_the_receiving_agent_even_inside_a_transport_span(self, otel_provider) -> None:
        exporter, provider = otel_provider
        tracer = provider.get_tracer("app")
        agent = Agent("lead", config=TestConfig("ok"), middleware=[TelemetryMiddleware(tracer_provider=provider)])
        carrier: dict[str, str] = {}
        with tracer.start_as_current_span("network.envelope") as envelope:
            inject(carrier)
            with tracer.start_as_current_span("HTTP"):
                await agent.ask("Go", dependencies={"ag2.otel.traceparent": carrier["traceparent"]})
        [agent_span] = [s for s in exporter.get_finished_spans() if s.name.startswith("invoke_agent ")]
        assert agent_span.parent is not None
        assert agent_span.parent.span_id == envelope.get_span_context().span_id

    async def test_final_answer_reaches_scorers_and_judge_after_worker_failure(self) -> None:
        worker = Agent("worker", config=TestConfig(RuntimeError("429")))
        lead = Agent(
            "lead",
            tools=[worker.as_tool(description="Research", name="custom"), cache],
            config=TestConfig(ToolCallEvent("custom", arguments='{"objective":"try"}'), ToolCallEvent("cache")),
        )
        judge = TrackingConfig(TestConfig('{"failed":false,"error_mode":"none","decisive_step":-1,"reasoning":"ok"}'))
        run = await run_agent(
            "Go",
            agent=lead,
            scorers=[
                no_tool_errors(),
                no_subagent_failures(),
                failure_attribution(),
                recorded_answer,
                failure_attribution(judge, key="judge"),
            ],
            store_dir=None,
        )
        [task] = run.tasks
        tools, workers, failure, answer, _ = task.feedback
        assert (tools.score, workers.score, failure.value) == (True, False, "none")
        assert answer.detail == {"body": "cached answer", "content": "cached answer"}
        [call] = judge.calls
        prompt = single_text_input(call)
        assert "## Final answer\ncached answer\n\n" in prompt.content

    @pytest.mark.parametrize("capture_content", [True, False])
    async def test_final_tool_recovers_without_another_llm_call(self, otel_provider, capture_content: bool) -> None:
        exporter, provider = otel_provider
        worker = Agent("worker", config=TestConfig(RuntimeError("outage")))
        lead = Agent(
            "lead",
            tools=[worker.as_tool(description="Research"), cache],
            config=TestConfig(ToolCallEvent("task_worker", arguments='{"objective":"go"}'), ToolCallEvent("cache")),
            middleware=[TelemetryMiddleware(tracer_provider=provider, capture_content=capture_content)],
        )
        with provider.get_tracer("app").start_as_current_span("HTTP request"):
            reply = await lead.ask("Go")
        assert reply.body == "cached answer"
        spans = exporter.get_finished_spans()
        if not capture_content:
            assert all("cached answer" not in span.to_json() for span in spans)
        replay = readable_spans_to_trace(spans)
        assert replay.has_final_answer
        source = InMemoryTraceSource([(TraceRef("replay"), replay)])
        run = await evaluate_traces(
            source, scorers=[no_subagent_failures(), failure_attribution(), recorded_answer], store_dir=None
        )
        [task] = run.tasks
        workers, failure, answer = task.feedback
        expected = {"body": reply.body, "content": reply.body} if capture_content else {}
        assert answer.detail == expected
        assert workers.score is False
        assert failure.value == "none"

    @pytest.mark.parametrize("instrument_worker", [True, False])
    @pytest.mark.parametrize("answered", [True, False])
    async def test_only_direct_delegations_are_graded_and_shown_to_the_judge(
        self, otel_provider, instrument_worker: bool, answered: bool
    ) -> None:
        exporter, provider = otel_provider
        leaf = Agent("leaf", config=TestConfig(RuntimeError("private failure")))
        nested = ToolCallEvent("task_leaf", arguments='{"objective":"private objective"}')
        worker = Agent(
            "worker",
            config=TestConfig(
                ModelResponse(ModelMessage("private plan"), tool_calls=ToolCallsEvent([nested])), "ready"
            ),
            tools=[leaf.as_tool(description="Research")],
            middleware=[TelemetryMiddleware(tracer_provider=provider, agent_name="worker")]
            if instrument_worker
            else [],
        )
        lead = Agent(
            "lead",
            config=TestConfig(
                ToolCallEvent("task_worker", arguments='{"objective":"go"}'),
                "done" if answered else ModelResponse(None),
            ),
            tools=[worker.as_tool(description="Research")],
            middleware=[TelemetryMiddleware(tracer_provider=provider, agent_name="lead")],
        )
        # The network envelope parents the lead turn, not every worker in the tree.
        reply = await lead.ask(
            "Go", dependencies={"ag2.otel.traceparent": "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01"}
        )
        live = Trace(events=await reply.history.get_events(), exception=None, duration_ms=0)
        replay = readable_spans_to_trace(exporter.get_finished_spans())
        if instrument_worker:
            assert replay.events_of(ToolCallEvent, name="task_leaf")
        source = InMemoryTraceSource([(TraceRef("live"), live), (TraceRef("replay"), replay)])
        verdict = '{"failed":false,"error_mode":"none","decisive_step":-1,"reasoning":"ok"}'
        judge = TrackingConfig(TestConfig(verdict, verdict))
        run = await evaluate_traces(
            source, scorers=[no_subagent_failures(), failure_attribution(judge)], store_dir=None
        )
        assert len(judge.calls) == (2 if answered else 0)
        for call in judge.calls:
            prompt = single_text_input(call)
            assert "private" not in prompt.content
            assert "sub-agent 'worker' completed" in prompt.content
        for task in run.tasks:
            workers, failure = task.feedback
            assert workers.score is True
            assert failure.value == ("none" if answered else "no_answer")


@pytest.mark.asyncio
@pytest.mark.parametrize(("capture_content", "max_chars"), [(True, 8192), (False, 8192), (True, 20)])
@pytest.mark.parametrize(("answer", "mode"), [("Private fallback", "none"), (None, "subagent_failure")])
async def test_parent_recovery_does_not_depend_on_content_capture(
    otel_provider, capture_content: bool, max_chars: int, answer: str | None, mode: str
) -> None:
    exporter, provider = otel_provider
    worker = Agent("researcher", config=TestConfig(RuntimeError("quota exhausted")))
    lead = Agent(
        "lead",
        tools=[worker.as_tool(description="Research", name="custom_research")],
        config=TestConfig(
            ToolCallEvent("custom_research", arguments='{"objective":"go"}'), answer or ModelResponse(None)
        ),
        middleware=[
            TelemetryMiddleware(
                tracer_provider=provider, capture_content=capture_content, max_tool_result_chars=max_chars
            )
        ],
    )
    reply = await lead.ask("Go")

    live = Trace(events=await reply.history.get_events(), exception=None, duration_ms=0)
    spans = exporter.get_finished_spans()
    replay = readable_spans_to_trace(spans)
    assert live.has_final_answer is (answer is not None)
    assert replay.has_final_answer is live.has_final_answer
    [result] = replay.events_of(ToolResultEvent)
    if not capture_content:
        assert all("Private fallback" not in span.to_json() for span in spans)
        *_, last = replay.events_of(ModelResponse)
        assert last.content is None
        assert result.result.parts == [TextInput("")]
    elif max_chars == 20:
        [part] = result.result.parts
        assert part.metadata == {"truncated": True}
    else:
        assert live.events_of(ToolResultEvent) == (result,)

    source = InMemoryTraceSource([(TraceRef("live"), live), (TraceRef("replay"), replay)])
    run = await evaluate_traces(
        source, store_dir=None, scorers=[no_tool_errors(), no_subagent_failures(), failure_attribution()]
    )
    assert len(run.tasks) == 2
    for task in run.tasks:
        tools, workers, failure = task.feedback
        assert tools.score is True
        assert workers.score is False
        assert failure.value == mode
        if mode == "subagent_failure":
            assert failure.detail == IsPartialDict({"responsible_agent": "researcher", "failed": True})
