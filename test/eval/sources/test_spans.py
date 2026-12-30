# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the public span-to-Trace adapter."""

import json
import logging
from dataclasses import replace

import pytest

from ag2.eval import Feedback, InMemoryTraceSource, Trace, TraceRef, evaluate_traces
from ag2.eval.scorers import no_tool_errors, tool_called
from ag2.eval.sources import (
    DEFAULT_CONVENTIONS,
    AG2GenAIConvention,
    OpenInferenceConvention,
    SpanData,
    spans_to_trace,
)
from ag2.eval.trace import TokenUsage
from ag2.events import (
    ChildEvent,
    HumanInputRequest,
    HumanMessage,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResultEvent,
    Usage,
    UsageEvent,
)

_MS = 1_000_000
_OI_KIND = "openinference.span.kind"


async def _tool_feedback(trace: Trace) -> tuple[Feedback, ...]:
    source = InMemoryTraceSource([(TraceRef("weather"), trace)])
    result = await evaluate_traces(source, scorers=[tool_called("get_weather"), no_tool_errors()], store_dir=None)
    [task] = result.tasks
    return task.feedback


class _NullConvention:
    """A caller's own reader that recognizes none of these spans."""

    def to_events(self, span: SpanData) -> list | None:
        return None


def _agent_span(start_ns: int = 0, end_ns: int = 500 * _MS) -> SpanData:
    return SpanData(
        name="invoke_agent test",
        span_id="root",
        parent_id=None,
        start_ns=start_ns,
        end_ns=end_ns,
        attributes={"ag2.span.type": "agent"},
    )


def _llm_span(
    start_ns: int,
    *,
    content: str = "hello",
    in_tok: int = 10,
    out_tok: int = 5,
    cache_create: int | None = None,
    cache_create_extended: int | None = None,
) -> SpanData:
    output = json.dumps([{"content": content, "role": "assistant"}])
    attributes: dict[str, object] = {
        "ag2.span.type": "llm",
        "gen_ai.usage.input_tokens": in_tok,
        "gen_ai.usage.output_tokens": out_tok,
        "gen_ai.output.messages": output,
        "gen_ai.response.model": "gpt-x",
        "gen_ai.response.finish_reasons": ["stop"],
    }
    if cache_create is not None:
        attributes["gen_ai.usage.cache_creation_input_tokens"] = cache_create
    if cache_create_extended is not None:
        attributes["gen_ai.usage.cache_creation_extended_input_tokens"] = cache_create_extended
    return SpanData(
        name="chat gpt-x",
        span_id=f"llm-{start_ns}",
        parent_id="root",
        start_ns=start_ns,
        end_ns=start_ns + 50 * _MS,
        attributes=attributes,
    )


def _tool_span(start_ns: int, *, name: str, call_id: str, args: str = "{}", result: str = "ok") -> SpanData:
    return SpanData(
        name=f"execute_tool {name}",
        span_id=f"tool-{call_id}",
        parent_id="root",
        start_ns=start_ns,
        end_ns=start_ns + 20 * _MS,
        attributes={
            "ag2.span.type": "tool",
            "gen_ai.tool.name": name,
            "gen_ai.tool.call.id": call_id,
            "gen_ai.tool.call.arguments": args,
            "gen_ai.tool.call.result": result,
        },
    )


def _worker_agent_span(start_ns: int, *, agent_name: str) -> SpanData:
    """A nested ``invoke_agent`` span — a sub-agent that is instrumented too."""
    return SpanData(
        name=f"invoke_agent {agent_name}",
        span_id=f"agent-{agent_name}",
        parent_id="root",
        start_ns=start_ns,
        end_ns=start_ns + 100 * _MS,
        attributes={"ag2.span.type": "agent", "gen_ai.agent.name": agent_name},
    )


def _usage_span(
    start_ns: int,
    *,
    kind: str,
    label: str | None = None,
    parent_id: str = "root",
    in_tok: int = 900,
    out_tok: int = 90,
    total: int = 990,
    cache_create: int = 7,
    cache_read: int = 3,
    cache_create_extended: int | None = None,
    thinking: int | None = None,
) -> SpanData:
    attributes: dict[str, object] = {
        "ag2.span.type": "usage",
        "ag2.usage.kind": kind,
        "gen_ai.usage.input_tokens": in_tok,
        "gen_ai.usage.output_tokens": out_tok,
        "ag2.usage.total_tokens": total,
    }
    if label is not None:
        attributes["ag2.usage.label"] = label
    if cache_create:
        attributes["gen_ai.usage.cache_creation_input_tokens"] = cache_create
    if cache_read:
        attributes["gen_ai.usage.cache_read_input_tokens"] = cache_read
    if cache_create_extended is not None:
        attributes["gen_ai.usage.cache_creation_extended_input_tokens"] = cache_create_extended
    if thinking is not None:
        attributes["gen_ai.usage.thinking_tokens"] = thinking
    return SpanData(
        name=f"record_usage {kind}",
        span_id=f"usage-{start_ns}",
        parent_id=parent_id,
        start_ns=start_ns,
        end_ns=start_ns,
        attributes=attributes,
    )


# OpenInference dialect span builders (openinference.span.kind + llm.*/tool.*).
def _oi_agent(start_ns: int = 0, end_ns: int = 500 * _MS) -> SpanData:
    return SpanData(
        name="Agent.run",
        span_id="root",
        parent_id=None,
        start_ns=start_ns,
        end_ns=end_ns,
        attributes={_OI_KIND: "AGENT"},
    )


def _oi_llm(
    start_ns: int,
    *,
    content: str = "hi",
    model: str = "gpt-4o-mini",
    in_tok: int | None = 10,
    out_tok: int | None = 5,
    total: int | None = None,
    cache_read: int | None = None,
    cache_write: int | None = None,
    reasoning: int | None = None,
) -> SpanData:
    attributes: dict[str, object] = {
        _OI_KIND: "LLM",
        "llm.output_messages.0.message.content": content,
        "llm.model_name": model,
        "llm.provider": "OpenAI",
    }
    if in_tok is not None:
        attributes["llm.token_count.prompt"] = in_tok
    if out_tok is not None:
        attributes["llm.token_count.completion"] = out_tok
    if total is not None:
        attributes["llm.token_count.total"] = total
    if cache_read is not None:
        attributes["llm.token_count.prompt_details.cache_read"] = cache_read
    if cache_write is not None:
        attributes["llm.token_count.prompt_details.cache_write"] = cache_write
    if reasoning is not None:
        attributes["llm.token_count.completion_details.reasoning"] = reasoning
    return SpanData(
        name="OpenAIChat.invoke",
        span_id=f"oi-llm-{start_ns}",
        parent_id="root",
        start_ns=start_ns,
        end_ns=start_ns + 50 * _MS,
        attributes=attributes,
    )


def _oi_tool(
    start_ns: int,
    *,
    name: str = "get_weather",
    args: str = '{"city": "Paris"}',
    result: str = "Sunny",
    status: str = "OK",
) -> SpanData:
    return SpanData(
        name=name,
        span_id=f"oi-tool-{start_ns}",
        parent_id="root",
        start_ns=start_ns,
        end_ns=start_ns + 10 * _MS,
        attributes={_OI_KIND: "TOOL", "tool.name": name, "tool.parameters": args, "output.value": result},
        status=status,
    )


class TestAG2GenAIConvention:
    """The AG2 gen_ai dialect (ag2.span.type + gen_ai.*) reconstructs into typed Trace events."""

    def test_llm_span_reconstructs_response_and_tokens(self) -> None:
        trace = spans_to_trace([_agent_span(), _llm_span(10 * _MS, in_tok=12, out_tok=7)])

        [response] = trace.events_of(ModelResponse)
        assert response.content == "hello"
        assert response.finish_reason == "stop"
        assert trace.tokens.input == 12
        assert trace.tokens.output == 7
        assert trace.tokens.total == 19

    def test_usage_span_reconstructs_the_accounting_event(self) -> None:
        trace = spans_to_trace([_agent_span(), _usage_span(20 * _MS, kind="subtask", label="worker")])

        [usage_event] = trace.events_of(UsageEvent)
        assert usage_event.usage == Usage(
            prompt_tokens=900,
            completion_tokens=90,
            total_tokens=990,
            cache_creation_input_tokens=7,
            cache_read_input_tokens=3,
        )
        assert usage_event.kind == "subtask"
        assert usage_event.label == "worker"

    def test_usage_span_reconstructs_extended_cache_writes(self) -> None:
        trace = spans_to_trace([
            _agent_span(),
            _usage_span(20 * _MS, kind="model_call", cache_create=1200, cache_create_extended=300),
        ])

        [usage_event] = trace.events_of(UsageEvent)
        assert usage_event.usage == Usage(
            prompt_tokens=900,
            completion_tokens=90,
            total_tokens=990,
            cache_creation_input_tokens=1200,
            cache_creation_extended_input_tokens=300,
            cache_read_input_tokens=3,
        )

    def test_llm_span_reconstructs_extended_cache_writes(self) -> None:
        trace = spans_to_trace([
            _agent_span(),
            _llm_span(10 * _MS, in_tok=12, out_tok=7, cache_create=1200, cache_create_extended=300),
        ])

        [response] = trace.events_of(ModelResponse)
        assert response.usage == Usage(
            prompt_tokens=12,
            completion_tokens=7,
            cache_creation_input_tokens=1200,
            cache_creation_extended_input_tokens=300,
        )

    @pytest.mark.parametrize(
        ("counts", "expected"),
        [
            pytest.param(
                {
                    "gen_ai.usage.cache_write.input_tokens": 7,
                    "ag2.usage.cache_creation_extended_input_tokens": 0,
                    "gen_ai.usage.cache_read.input_tokens": 3,
                    "gen_ai.usage.reasoning.output_tokens": 2,
                },
                Usage(
                    10,
                    5,
                    cache_creation_input_tokens=7,
                    cache_creation_extended_input_tokens=0,
                    cache_read_input_tokens=3,
                    thinking_tokens=2,
                ),
                id="current-keys-only",
            ),
            pytest.param(
                {
                    "gen_ai.usage.cache_write.input_tokens": 0,
                    "gen_ai.usage.cache_creation.input_tokens": 4,
                    "gen_ai.usage.cache_creation_input_tokens": 3,
                    "ag2.usage.cache_creation_extended_input_tokens": 0,
                    "gen_ai.usage.cache_creation_extended_input_tokens": 1,
                    "gen_ai.usage.cache_read.input_tokens": 0,
                    "gen_ai.usage.cache_read_input_tokens": 2,
                    "gen_ai.usage.reasoning.output_tokens": 0,
                    "gen_ai.usage.thinking_tokens": 1,
                },
                Usage(
                    10,
                    5,
                    cache_creation_input_tokens=0,
                    cache_creation_extended_input_tokens=0,
                    cache_read_input_tokens=0,
                    thinking_tokens=0,
                ),
                id="current-zero-overrides-aliases",
            ),
            pytest.param(
                {"gen_ai.usage.cache_creation.input_tokens": 7},
                Usage(10, 5, cache_creation_input_tokens=7),
                id="earlier-otel-cache-key",
            ),
            pytest.param(
                {"gen_ai.usage.thinking_tokens": 2},
                Usage(10, 5, thinking_tokens=2),
                id="legacy-thinking-key",
            ),
        ],
    )
    def test_token_attributes_on_llm_and_usage_spans(self, counts: dict[str, int], expected: Usage) -> None:
        llm = _llm_span(0)
        usage = _usage_span(1, kind="model_call", in_tok=10, out_tok=5, total=15, cache_create=0, cache_read=0)
        trace = spans_to_trace([
            _agent_span(),
            replace(llm, attributes={**llm.attributes, **counts}),
            replace(usage, attributes={**usage.attributes, **counts}),
        ])

        [response] = trace.events_of(ModelResponse)
        [event] = trace.events_of(UsageEvent)
        assert response.usage == expected
        assert event.usage == replace(expected, total_tokens=15)

    def test_usage_span_and_the_llm_span_it_accompanies_count_once(self) -> None:
        """A main-loop call produces both spans — exactly one accounting event."""
        trace = spans_to_trace([
            _agent_span(),
            _llm_span(10 * _MS, in_tok=12, out_tok=7),
            _usage_span(11 * _MS, kind="model_call", in_tok=12, out_tok=7, total=19, cache_create=0, cache_read=0),
        ])

        assert len(trace.events_of(UsageEvent)) == 1

    def test_llm_span_does_not_synthesize_when_the_trace_records_usage(self) -> None:
        """AG2 records usage as its own span, so synthesizing as well would double-count."""
        trace = spans_to_trace([
            _agent_span(),
            _llm_span(10 * _MS, in_tok=12, out_tok=7),
            _usage_span(11 * _MS, kind="model_call", in_tok=12, out_tok=7, total=19, cache_create=0, cache_read=0),
            _llm_span(30 * _MS, in_tok=1, out_tok=1),
            _usage_span(31 * _MS, kind="model_call", in_tok=1, out_tok=1, total=2, cache_create=0, cache_read=0),
        ])

        assert [int(e.usage.total_tokens or 0) for e in trace.events_of(UsageEvent)] == [19, 2]

    def test_an_instrumented_worker_is_not_counted_twice(self) -> None:
        """A rollup and the worker's own accounting are the same tokens.

        ``UsageReport``'s no-double-count invariant rests on a sub-agent's
        per-call events staying on its private stream. A span tree flattens
        every instrumented agent into one trace, so when the worker is
        instrumented too, both readings are present and the rollup is the
        redundant one.
        """
        trace = spans_to_trace([
            _agent_span(),
            _usage_span(10 * _MS, kind="model_call", in_tok=100, out_tok=10, total=110, cache_create=0, cache_read=0),
            _worker_agent_span(20 * _MS, agent_name="worker"),
            _usage_span(
                21 * _MS,
                kind="model_call",
                parent_id="agent-worker",
                in_tok=900,
                out_tok=90,
                total=990,
                cache_create=0,
                cache_read=0,
            ),
            _usage_span(
                22 * _MS,
                kind="subtask",
                label="worker",
                in_tok=900,
                out_tok=90,
                total=990,
                cache_create=0,
                cache_read=0,
            ),
        ])

        assert [e.kind for e in trace.events_of(UsageEvent)] == ["model_call", "model_call"]
        assert trace.tokens.total == 1100

    def test_a_rollup_is_kept_when_its_worker_is_not_instrumented(self) -> None:
        """The ordinary case — the rollup is the only record of the worker's spend."""
        trace = spans_to_trace([
            _agent_span(),
            _usage_span(10 * _MS, kind="model_call", in_tok=100, out_tok=10, total=110, cache_create=0, cache_read=0),
            _usage_span(
                20 * _MS,
                kind="subtask",
                label="worker",
                in_tok=900,
                out_tok=90,
                total=990,
                cache_create=0,
                cache_read=0,
            ),
        ])

        assert [e.kind for e in trace.events_of(UsageEvent)] == ["model_call", "subtask"]
        assert trace.tokens.total == 1100

    def test_supplying_the_default_conventions_reads_the_same_as_omitting_them(self) -> None:
        """``conventions=DEFAULT_CONVENTIONS`` reads as a no-op and must behave as one.

        Choosing a reader says what a *span* means; it does not make the same
        delegation bill twice. Gating rollup dedupe on ``conventions is None``
        double-counted every instrumented sub-agent for anyone who spelled the
        defaults out — or who added a reader of their own alongside them.
        """
        spans = [
            _agent_span(),
            _usage_span(10 * _MS, kind="model_call", in_tok=100, out_tok=10, total=110, cache_create=0, cache_read=0),
            _worker_agent_span(20 * _MS, agent_name="worker"),
            _usage_span(
                21 * _MS,
                kind="model_call",
                parent_id="agent-worker",
                in_tok=900,
                out_tok=90,
                total=990,
                cache_create=0,
                cache_read=0,
            ),
            _usage_span(
                22 * _MS,
                kind="subtask",
                label="worker",
                in_tok=900,
                out_tok=90,
                total=990,
                cache_create=0,
                cache_read=0,
            ),
        ]

        assert spans_to_trace(spans, conventions=DEFAULT_CONVENTIONS).tokens == spans_to_trace(spans).tokens
        assert spans_to_trace(spans, conventions=DEFAULT_CONVENTIONS).tokens.total == 1100

    def test_supplying_the_default_conventions_keeps_back_compat_synthesis(self) -> None:
        """Whether counts live on LLM spans is a fact about the trace, not a caller preference.

        ``DEFAULT_CONVENTIONS`` holds an ``AG2GenAIConvention`` built with
        synthesis off, so passing it — the natural way to extend the readers —
        reported **zero** for every archived trace.
        """
        spans = [_agent_span(), _llm_span(10 * _MS, in_tok=12, out_tok=7)]

        assert spans_to_trace(spans, conventions=DEFAULT_CONVENTIONS).tokens.total == 19
        assert spans_to_trace(spans, conventions=(*DEFAULT_CONVENTIONS, _NullConvention())).tokens.total == 19

    def test_a_nested_agent_that_produced_no_rollup_cancels_nothing(self) -> None:
        """An instrumented agent reached by a plain ``ask`` has no rollup of its own.

        ``as_tool``/``run_task`` roll a sub-agent's spend up onto the parent;
        ``await other.ask(...)`` from inside a tool does not. Matching a rollup
        on value alone let that agent's spend cancel an *unrelated*
        uninstrumented worker's rollup of the same size, losing those tokens.
        The rollup's label and the agent span's name identify who is whose.
        """
        trace = spans_to_trace([
            _agent_span(),
            _usage_span(10 * _MS, kind="model_call", in_tok=10, out_tok=1, total=11, cache_create=0, cache_read=0),
            # instrumented, invoked by plain ask() -> usage spans, no rollup
            _worker_agent_span(20 * _MS, agent_name="sidecar"),
            _usage_span(
                21 * _MS,
                kind="model_call",
                parent_id="agent-sidecar",
                in_tok=100,
                out_tok=10,
                total=110,
                cache_create=0,
                cache_read=0,
            ),
            # uninstrumented, delegated -> a rollup of exactly the same size
            _usage_span(
                30 * _MS,
                kind="subtask",
                label="blind",
                in_tok=100,
                out_tok=10,
                total=110,
                cache_create=0,
                cache_read=0,
            ),
        ])

        assert [e.kind for e in trace.events_of(UsageEvent)] == ["model_call", "model_call", "subtask"]
        assert trace.tokens.total == 231

    def test_an_unnamed_nested_agent_still_cancels_its_rollup_by_value(self) -> None:
        """``agent_name`` is optional; the span then says ``"unknown"``.

        That names nobody, so value-only matching remains the best available
        signal and the rollup is still recognized as the redundant reading.
        """
        trace = spans_to_trace([
            _agent_span(),
            _worker_agent_span(20 * _MS, agent_name="unknown"),
            _usage_span(
                21 * _MS,
                kind="model_call",
                parent_id="agent-unknown",
                in_tok=900,
                out_tok=90,
                total=990,
                cache_create=0,
                cache_read=0,
            ),
            _usage_span(
                22 * _MS,
                kind="subtask",
                label="worker",
                in_tok=900,
                out_tok=90,
                total=990,
                cache_create=0,
                cache_read=0,
            ),
        ])

        assert [e.kind for e in trace.events_of(UsageEvent)] == ["model_call"]
        assert trace.tokens.total == 990

    def test_trace_captured_before_usage_spans_still_reports_its_tokens(self) -> None:
        """Spans exported by an older AG2 carry counts on the LLM span alone.

        Reading only the accounting event would report zero for every archived
        trace, which is a regression rather than the intended correction.
        """
        trace = spans_to_trace([_agent_span(), _llm_span(10 * _MS, in_tok=12, out_tok=7)])

        [usage_event] = trace.events_of(UsageEvent)
        assert usage_event.usage == Usage(prompt_tokens=12, completion_tokens=7)
        assert trace.tokens.total == 19

    @pytest.mark.asyncio
    async def test_tool_span_success_reconstructs_call_and_result(self) -> None:
        trace = spans_to_trace([
            _agent_span(),
            _tool_span(10 * _MS, name="get_weather", call_id="c1", args='{"city": "NYC"}'),
        ])

        [call] = trace.events_of(ToolCallEvent, name="get_weather")
        assert call.id == "c1"
        assert call.arguments == '{"city": "NYC"}'
        assert len(trace.events_of(ToolResultEvent)) == 1
        assert len(trace.events_of(ToolErrorEvent)) == 0

        assert await _tool_feedback(trace) == (
            Feedback(key="tool_called[get_weather]", score=True),
            Feedback(key="no_tool_errors", score=True),
        )

    def test_tool_span_result_part_carries_no_truncation_metadata_by_default(self) -> None:
        trace = spans_to_trace([_agent_span(), _tool_span(10 * _MS, name="get_weather", call_id="c1")])

        [result] = trace.events_of(ToolResultEvent)
        assert result.result.parts == [TextInput("ok", metadata={})]

    def test_tool_span_truncation_flag_lands_on_the_result_part(self) -> None:
        span = _tool_span(10 * _MS, name="dump", call_id="c1", result='{"rows": ["x...[truncated]')
        span = replace(span, attributes={**span.attributes, "ag2.tool.call.result.truncated": True})
        trace = spans_to_trace([_agent_span(), span])

        [result] = trace.events_of(ToolResultEvent)
        assert result.result.parts == [TextInput('{"rows": ["x...[truncated]', metadata={"truncated": True})]

    @pytest.mark.asyncio
    async def test_tool_span_error_reconstructs_tool_error_event(self) -> None:
        span = _tool_span(10 * _MS, name="get_weather", call_id="c2")
        attributes = {k: v for k, v in span.attributes.items() if k != "gen_ai.tool.call.result"}
        trace = spans_to_trace([_agent_span(), replace(span, attributes=attributes, status="ERROR")])

        [error] = trace.events_of(ToolErrorEvent)
        assert error.name == "get_weather"
        assert await _tool_feedback(trace) == (
            Feedback(key="tool_called[get_weather]", score=True),
            Feedback(key="no_tool_errors", score=False),
        )

    def test_human_input_span_reconstructs_request_and_message(self) -> None:
        human = SpanData(
            name="await_human_input",
            span_id="h1",
            parent_id="root",
            start_ns=10 * _MS,
            end_ns=20 * _MS,
            attributes={
                "ag2.span.type": "human_input",
                "ag2.human_input.prompt": "approve?",
                "ag2.human_input.response": "yes",
            },
        )
        trace = spans_to_trace([_agent_span(), human])

        assert [e.content for e in trace.events_of(HumanInputRequest)] == ["approve?"]
        assert [e.content for e in trace.events_of(HumanMessage)] == ["yes"]


class TestOpenInferenceConvention:
    """The OpenInference dialect (openinference.span.kind + llm.*/tool.*) reconstructs into typed Trace events."""

    def test_worker_llm_under_delegation_tool_is_not_a_parent_step(self) -> None:
        # A provider may export a chat span without an intervening worker agent span.
        tool = _tool_span(1, name="custom", call_id="call")
        delegation = replace(tool, attributes={**tool.attributes, "ag2.subagent.status": "completed"})
        chat = replace(_oi_llm(2, content="private plan"), parent_id=delegation.span_id)
        trace = spans_to_trace([_agent_span(), delegation, chat])

        [reply] = trace.events_of(ModelResponse)
        assert [event.inner for event in trace.events if isinstance(event, ChildEvent)] == [reply]
        assert not trace.has_final_answer

    def test_llm_reconstructs_model_response(self) -> None:
        trace = spans_to_trace([
            _oi_agent(),
            _oi_llm(100 * _MS, content="The weather is sunny.", in_tok=62, out_tok=14),
        ])
        [resp] = trace.events_of(ModelResponse)
        assert resp.content == "The weather is sunny."
        assert resp.model == "gpt-4o-mini"
        assert trace.tokens.input == 62
        assert trace.tokens.output == 14

    @pytest.mark.asyncio
    async def test_tool_reconstructs_call_and_result(self) -> None:
        trace = spans_to_trace([_oi_agent(), _oi_tool(100 * _MS, name="get_weather", args='{"city": "Paris"}')])
        [call] = trace.events_of(ToolCallEvent)
        assert call.name == "get_weather"
        assert call.arguments == '{"city": "Paris"}'
        assert len(trace.events_of(ToolResultEvent)) == 1
        assert await _tool_feedback(trace) == (
            Feedback(key="tool_called[get_weather]", score=True),
            Feedback(key="no_tool_errors", score=True),
        )

    def test_llm_synthesizes_an_accounting_event(self) -> None:
        """A foreign producer emits no ``UsageEvent``, so its per-call usage is synthesized.

        Without this the trace carries no accounting record at all, and it would
        report zero tokens once ``Trace.tokens`` reads that record — a regression
        for people running third-party instrumentors who changed nothing.
        """
        trace = spans_to_trace([_oi_agent(), _oi_llm(100 * _MS, in_tok=62, out_tok=14)])

        [usage_event] = trace.events_of(UsageEvent)
        assert usage_event.usage == Usage(prompt_tokens=62, completion_tokens=14)
        assert usage_event.kind == "model_call"
        assert usage_event.model == "gpt-4o-mini"
        assert usage_event.provider == "OpenAI"

    def test_cache_read_matches_the_gen_ai_dialect(self) -> None:
        """Prompt-cache hits on an OpenInference LLM span reach ``trace.tokens.cache_read``."""
        genai = spans_to_trace([
            _agent_span(),
            _usage_span(
                10 * _MS,
                kind="model_call",
                in_tok=1000,
                out_tok=50,
                total=1050,
                cache_create=0,
                cache_read=800,
            ),
        ])
        openinference = spans_to_trace([
            _oi_agent(),
            _oi_llm(100 * _MS, in_tok=1000, out_tok=50, total=1050, cache_read=800),
        ])

        assert genai.tokens == TokenUsage(input=1000, output=50, cache_read=800)
        assert openinference.tokens == genai.tokens
        [response] = openinference.events_of(ModelResponse)
        [usage_event] = openinference.events_of(UsageEvent)
        assert response.usage == usage_event.usage
        assert usage_event.usage == genai.events_of(UsageEvent)[0].usage

    def test_cache_write_matches_the_gen_ai_dialect(self) -> None:
        """``llm.token_count.prompt_details.cache_write`` is cache creation, as in gen_ai."""
        genai = spans_to_trace([
            _agent_span(),
            _usage_span(
                10 * _MS,
                kind="model_call",
                in_tok=1000,
                out_tok=50,
                total=1050,
                cache_create=40,
                cache_read=0,
            ),
        ])
        openinference = spans_to_trace([
            _oi_agent(),
            _oi_llm(100 * _MS, in_tok=1000, out_tok=50, total=1050, cache_write=40),
        ])

        assert genai.tokens == TokenUsage(input=1000, output=50, cache_creation=40)
        assert openinference.tokens == genai.tokens
        assert openinference.events_of(UsageEvent)[0].usage == genai.events_of(UsageEvent)[0].usage

    def test_reasoning_matches_the_gen_ai_dialect(self) -> None:
        """``llm.token_count.completion_details.reasoning`` is ``thinking_tokens``, as in gen_ai."""
        genai = spans_to_trace([
            _agent_span(),
            _usage_span(
                10 * _MS,
                kind="model_call",
                in_tok=100,
                out_tok=30,
                total=130,
                cache_create=0,
                cache_read=0,
                thinking=18,
            ),
        ])
        openinference = spans_to_trace([
            _oi_agent(),
            _oi_llm(100 * _MS, in_tok=100, out_tok=30, total=130, reasoning=18),
        ])

        assert openinference.events_of(ModelResponse)[0].usage.thinking_tokens == 18
        assert openinference.events_of(UsageEvent)[0].usage == genai.events_of(UsageEvent)[0].usage

    def test_reported_total_matches_the_gen_ai_dialect(self) -> None:
        """``llm.token_count.total`` is copied, including when it is not input + output."""
        genai = spans_to_trace([
            _agent_span(),
            _usage_span(
                10 * _MS,
                kind="model_call",
                in_tok=1000,
                out_tok=50,
                total=1300,
                cache_create=0,
                cache_read=0,
            ),
        ])
        openinference = spans_to_trace([
            _oi_agent(),
            _oi_llm(100 * _MS, in_tok=1000, out_tok=50, total=1300),
        ])

        assert genai.events_of(UsageEvent)[0].usage.total_tokens == 1300
        assert openinference.events_of(UsageEvent)[0].usage == genai.events_of(UsageEvent)[0].usage
        assert openinference.tokens.total == 1050

    def test_token_details_sum_across_llm_spans(self) -> None:
        """Each LLM span contributes its own cache, reasoning, and total counts."""
        trace = spans_to_trace([
            _oi_agent(),
            _oi_llm(100 * _MS, in_tok=100, out_tok=20, total=140, cache_read=80, cache_write=10, reasoning=5),
            _oi_llm(200 * _MS, in_tok=200, out_tok=30, total=260, cache_read=50, cache_write=15, reasoning=15),
        ])

        assert trace.tokens == TokenUsage(input=300, output=50, cache_creation=25, cache_read=130)
        assert sum((event.usage for event in trace.events_of(UsageEvent)), Usage()) == Usage(
            prompt_tokens=300,
            completion_tokens=50,
            total_tokens=400,
            cache_read_input_tokens=130,
            cache_creation_input_tokens=25,
            thinking_tokens=20,
        )

    def test_missing_token_details_stay_absent(self) -> None:
        """Prompt and completion alone do not invent cache, reasoning, or a provider total."""
        trace = spans_to_trace([_oi_agent(), _oi_llm(100 * _MS, in_tok=62, out_tok=14)])

        [usage_event] = trace.events_of(UsageEvent)
        assert usage_event.usage == Usage(prompt_tokens=62, completion_tokens=14)
        assert trace.tokens == TokenUsage(input=62, output=14)
        assert trace.tokens.total == 76

    def test_zero_token_details_are_kept(self) -> None:
        """An explicit zero is a reported count, distinct from a missing field."""
        trace = spans_to_trace([
            _oi_agent(),
            _oi_llm(100 * _MS, in_tok=10, out_tok=4, total=0, cache_read=0, cache_write=0, reasoning=0),
        ])

        [usage_event] = trace.events_of(UsageEvent)
        assert usage_event.usage == Usage(
            prompt_tokens=10,
            completion_tokens=4,
            total_tokens=0,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
            thinking_tokens=0,
        )
        assert trace.tokens == TokenUsage(input=10, output=4)

    def test_detail_counts_stand_in_when_prompt_and_completion_are_absent(self) -> None:
        """A breakdown with no prompt or completion is still an accounting record."""
        trace = spans_to_trace([
            _oi_agent(),
            _oi_llm(100 * _MS, in_tok=None, out_tok=None, total=1050, cache_read=800, cache_write=40, reasoning=12),
        ])

        expected = Usage(
            total_tokens=1050,
            cache_read_input_tokens=800,
            cache_creation_input_tokens=40,
            thinking_tokens=12,
        )
        [response] = trace.events_of(ModelResponse)
        [usage_event] = trace.events_of(UsageEvent)
        assert response.usage == expected
        assert usage_event.usage == expected
        assert trace.tokens == TokenUsage(cache_creation=40, cache_read=800)

    def test_llm_without_usage_synthesizes_nothing(self) -> None:
        """No counts declared is not the same as a call that cost nothing."""
        bare = SpanData(
            name="OpenAIChat.invoke",
            span_id="oi-llm-bare",
            parent_id="root",
            start_ns=100 * _MS,
            end_ns=150 * _MS,
            attributes={_OI_KIND: "LLM", "llm.model_name": "gpt-4o-mini"},
        )

        trace = spans_to_trace([_oi_agent(), bare])

        assert trace.events_of(UsageEvent) == ()
        assert len(trace.events_of(ModelResponse)) == 1


class TestConventionDispatch:
    """How ``spans_to_trace`` selects a reader across dialects (auto-detect, mix, override)."""

    def test_openinference_auto_detected_by_default(self) -> None:
        """No explicit conventions → spans_to_trace still recognizes OpenInference (auto-detect)."""
        trace = spans_to_trace([_oi_agent(), _oi_tool(100 * _MS), _oi_llm(200 * _MS, content="done")])
        assert [type(e).__name__ for e in trace.events] == [
            "ToolCallEvent",
            "ToolResultEvent",
            "ModelResponse",
            "UsageEvent",
        ]

    def test_mixed_dialect_trace_uses_both_readers(self) -> None:
        """One trace with an AG2 span and an OpenInference span → both reconstruct (multiple readers, one trace)."""
        trace = spans_to_trace([_agent_span(), _llm_span(100 * _MS), _oi_tool(200 * _MS, name="lookup")])
        assert len(trace.events_of(ModelResponse)) == 1  # AG2 llm span
        assert [c.name for c in trace.events_of(ToolCallEvent)] == ["lookup"]  # OpenInference tool span

    def test_unrecognized_spans_warn_and_produce_no_events(self, caplog) -> None:
        """A span in no known dialect is skipped; an all-unrecognized trace warns instead of silently grading empty."""
        noise = SpanData(
            name="GET /api", span_id="x", parent_id=None, start_ns=0, end_ns=_MS, attributes={"http.method": "GET"}
        )
        with caplog.at_level(logging.WARNING):
            trace = spans_to_trace([noise])
        assert not trace.events
        assert "0 events" in caplog.text

    def test_pinning_a_single_convention_skips_other_dialects(self) -> None:
        """conventions=[AG2GenAIConvention()] ignores OpenInference spans (the override escape hatch)."""
        ag2_only = spans_to_trace([_oi_agent(), _oi_llm(100 * _MS)], conventions=[AG2GenAIConvention()])
        assert not ag2_only.events
        oi_only = spans_to_trace([_oi_agent(), _oi_llm(100 * _MS)], conventions=[OpenInferenceConvention()])
        assert len(oi_only.events_of(ModelResponse)) == 1


class TestTraceAssembly:
    """Dialect-independent envelope: event ordering, duration, and root-span exception."""

    def test_events_are_ordered_by_span_start_time(self) -> None:
        trace = spans_to_trace([
            _tool_span(300 * _MS, name="second", call_id="c2"),
            _agent_span(),
            _llm_span(100 * _MS),
            _tool_span(200 * _MS, name="first", call_id="c1"),
        ])

        kinds = [type(e).__name__ for e in trace.events]
        # llm(100), with its back-compat usage synthesized alongside (this trace
        # records no usage spans) -> tool first(200): call+result -> tool
        # second(300): call+result
        assert kinds == [
            "ModelResponse",
            "UsageEvent",
            "ToolCallEvent",
            "ToolResultEvent",
            "ToolCallEvent",
            "ToolResultEvent",
        ]
        assert [c.name for c in trace.events_of(ToolCallEvent)] == ["first", "second"]

    def test_legacy_replay_distinguishes_a_gateway_call_from_a_follow_up_tool(self) -> None:
        chat = _llm_span(10 * _MS, content="done")
        gateway = _tool_span(20 * _MS, name="add", call_id="call")
        follow_up = _tool_span(70 * _MS, name="add", call_id="call")

        assert spans_to_trace([_agent_span(), chat, gateway]).has_final_answer
        assert not spans_to_trace([_agent_span(), chat, follow_up]).has_final_answer

    def test_legacy_stacked_telemetry_keeps_the_model_answer_local(self) -> None:
        # Agent-level and ask-level telemetry used to record the same turn twice
        # without an outer span ID: invoke_agent -> invoke_agent -> chat -> chat.
        outer = _agent_span()
        inner = replace(outer, span_id="inner", parent_id=outer.span_id, start_ns=1)
        chat = replace(_llm_span(2, content="ready"), parent_id=inner.span_id)
        duplicate = replace(chat, span_id="inner-chat", parent_id=chat.span_id, start_ns=3)

        trace = spans_to_trace([outer, inner, chat, duplicate])

        assert trace.has_final_answer
        assert not any(isinstance(event, ChildEvent) for event in trace.events)

    def test_duration_from_root_agent_span(self) -> None:
        trace = spans_to_trace([_agent_span(start_ns=0, end_ns=750 * _MS), _llm_span(100 * _MS)])
        assert trace.duration_ms == 750

    def test_explicit_duration_override(self) -> None:
        trace = spans_to_trace([_agent_span(end_ns=750 * _MS)], duration_ms=1234)
        assert trace.duration_ms == 1234

    def test_errored_agent_span_reconstructs_trace_exception(self) -> None:
        """A failed root still signals a crash even without an exception event."""
        errored = replace(_agent_span(), status="ERROR")
        trace = spans_to_trace([errored, _llm_span(100 * _MS)])
        assert trace.exception is not None

    def test_ok_agent_span_leaves_trace_exception_none(self) -> None:
        """A successful agent span → trace.exception is None (handled errors don't count as a crash)."""
        trace = spans_to_trace([_agent_span(), _llm_span(100 * _MS)])
        assert trace.exception is None
