# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Live round-trip fidelity: a Trace reconstructed from spans must match the
Trace captured from the in-memory event stream, on what scorers actually read.

Runs a real (mocked-LLM) agent with ``TelemetryMiddleware`` while capturing
both the live event stream (via a public observer) and the
emitted spans. The two Traces are compared on scorer-relevant projections, so
a divergence between what telemetry emits and what scorers expect surfaces here
rather than silently scoring a replayed trace incorrectly.
"""

import pytest
from dirty_equals import HasAttributes, IsInstance, IsJson, IsStr

pytest.importorskip("opentelemetry.sdk")

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ag2 import Agent
from ag2.eval import Feedback, InMemoryTraceSource, TraceRef, evaluate_traces, readable_spans_to_trace
from ag2.eval.scorers import no_tool_errors, tool_called
from ag2.eval.trace import TokenUsage, Trace
from ag2.events import (
    BaseEvent,
    ModelMessage,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResultEvent,
    Usage,
    UsageEvent,
)
from ag2.middleware.builtin.telemetry import TelemetryMiddleware
from ag2.observers import observer
from ag2.testing import TestConfig
from ag2.tools import tool
from ag2.usage import UsageReport


async def _live_trace(agent: Agent, prompt: str) -> Trace:
    events: list[BaseEvent] = []

    async def record(event: BaseEvent) -> None:
        events.append(event)

    await agent.ask(prompt, observers=[observer(callback=record, sync_to_thread=False)])
    return Trace(events=events, exception=None, duration_ms=0)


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

    live = await _live_trace(agent, "Hi")
    spans = readable_spans_to_trace(exporter.get_finished_spans())

    assert spans.tokens == live.tokens == TokenUsage(input=11, output=4)
    [response] = spans.events_of(ModelResponse)
    [original] = live.events_of(ModelResponse)
    assert response.content == original.content == "Hello there!"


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

    live = await _live_trace(agent, "Weather in NYC?")
    spans = readable_spans_to_trace(exporter.get_finished_spans())

    def calls(trace: Trace) -> list[tuple[str, str]]:
        return [(c.name, c.arguments) for c in trace.events_of(ToolCallEvent)]

    assert calls(spans) == calls(live)
    assert calls(spans) == [("get_weather", '{"city": "NYC"}')]
    assert len(spans.events_of(ToolResultEvent)) == len(live.events_of(ToolResultEvent)) == 1
    assert len(spans.events_of(ToolErrorEvent)) == len(live.events_of(ToolErrorEvent)) == 0

    source = InMemoryTraceSource([(TraceRef("live"), live), (TraceRef("spans"), spans)])
    result = await evaluate_traces(source, scorers=[tool_called("get_weather"), no_tool_errors()], store_dir=None)
    [original, reconstructed] = result.tasks
    assert original.feedback == reconstructed.feedback
    assert reconstructed.feedback == (
        Feedback(key="tool_called[get_weather]", score=True),
        Feedback(key="no_tool_errors", score=True),
    )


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

    live = await _live_trace(agent, "Hi")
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

    The worker is deliberately uninstrumented. Its usage reaches the parent's
    stream, where the parent's telemetry records it.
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

    live = await _live_trace(coordinator, "Tell me about X")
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

    [result] = trace.events_of(ToolResultEvent)
    assert result.name == "lookup_order"
    assert "A-42 shipped" in str(result.result)
    assert len(trace.events_of(ToolErrorEvent)) == 0
