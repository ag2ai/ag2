# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from collections.abc import Generator
from dataclasses import dataclass
from typing import Literal

import pytest
from dirty_equals import IsList, IsPartialDict, IsStr
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import BaseModel

from ag2 import Agent, Context, ImageInput, MemoryStream, TextInput, ToolResult
from ag2.compact import CompactTrigger, CompactionSummary, SummarizeCompact
from ag2.events import (
    BaseEvent,
    BuiltinToolCallEvent,
    BuiltinToolResultEvent,
    FileIdInput,
    HumanInputRequest,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolResultEvent,
    ToolResultsEvent,
    Usage,
    UsageEvent,
)
from ag2.exceptions import HumanInputFailedError
from ag2.knowledge import KnowledgePlugin, MemoryKnowledgeStore
from ag2.middleware import TelemetryMiddleware
from ag2.middleware.builtin.telemetry import MAX_TOOL_RESULT_CHARS
from ag2.testing import Gate, TestConfig, TrackingConfig
from test._helpers import ScriptedHuman


@dataclass
class _Trace:
    provider: TracerProvider
    exporter: InMemorySpanExporter
    middleware: TelemetryMiddleware

    def spans(self, kind: str) -> list[ReadableSpan]:
        return [s for s in self.exporter.get_finished_spans() if _attrs(s)["ag2.span.type"] == kind]

    def one(self, kind: str) -> ReadableSpan:
        [span] = self.spans(kind)
        return span


@pytest.fixture
def trace() -> Generator[_Trace]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    try:
        yield _Trace(provider, exporter, TelemetryMiddleware(tracer_provider=provider, agent_name="assistant"))
    finally:
        provider.shutdown()


def _attrs(span: ReadableSpan) -> dict[str, object]:
    assert span.attributes is not None
    return dict(span.attributes)


def _messages(span: ReadableSpan, direction: Literal["input", "output"] = "input") -> list[dict[str, object]]:
    raw = _attrs(span)[f"gen_ai.{direction}.messages"]
    assert isinstance(raw, str)
    messages: object = json.loads(raw)
    assert isinstance(messages, list) and all(isinstance(message, dict) for message in messages)
    return messages


def _response(prompt: int = 10, completion: int = 1) -> ModelResponse:
    return ModelResponse(ModelMessage("Hi!"), usage=Usage(prompt_tokens=prompt, completion_tokens=completion))


@pytest.mark.asyncio
class TestTurnSpans:
    async def test_turn_parents_the_chat_without_extra_attributes(self, trace: _Trace) -> None:
        agent = Agent("assistant", config=TestConfig(_response(5, 3)), middleware=[trace.middleware])

        await agent.ask("Hello")

        turn = trace.one("agent")
        assert turn.name == "invoke_agent assistant"
        assert _attrs(turn) == IsPartialDict({
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": "assistant",
        })
        assert turn.context is not None
        assert trace.one("llm").parent == turn.context
        for span in trace.exporter.get_finished_spans():
            assert "ag2.org.id" not in _attrs(span)

    @pytest.mark.parametrize(
        ("provider", "model", "resolved"),
        [
            pytest.param("openai", "gpt-4o-mini", None, id="configured"),
            pytest.param(None, None, "gpt-4o-mini-2024-07-18", id="detected"),
            pytest.param("custom-provider", "custom-model", "gpt-4o-mini-resolved", id="override"),
        ],
    )
    async def test_request_and_response_metadata(
        self, trace: _Trace, provider: str | None, model: str | None, resolved: str | None
    ) -> None:
        response = ModelResponse(
            ModelMessage("Hi!"),
            model=resolved,
            provider="openai" if resolved else None,
            finish_reason="stop",
            usage=Usage(prompt_tokens=10, completion_tokens=5),
        )
        telemetry = TelemetryMiddleware(tracer_provider=trace.provider, provider_name=provider, model_name=model)
        agent = Agent("assistant", config=TestConfig(response), middleware=[telemetry])

        await agent.ask("Hello")

        chat = trace.one("llm")
        assert chat.name == f"chat {model or resolved}"
        assert _attrs(chat) == IsPartialDict({
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": provider or "openai",
            "gen_ai.request.model": model or resolved,
            "gen_ai.response.model": resolved or model,
            "gen_ai.response.finish_reasons": ("stop",),
            "gen_ai.usage.input_tokens": 10,
            "gen_ai.usage.output_tokens": 5,
        })

    async def test_extra_attributes_on_every_span(self, trace: _Trace) -> None:
        def echo(msg: str) -> str:
            return msg

        extra = {"ag2.org.id": "org-123", "deployment": "prod"}
        agent = Agent(
            "assistant",
            config=TestConfig(ToolCallEvent("echo", arguments='{"msg": "hi"}'), _response()),
            tools=[echo],
            middleware=[TelemetryMiddleware(tracer_provider=trace.provider, span_attributes=extra)],
        )

        await agent.ask("Go")

        spans = trace.exporter.get_finished_spans()
        assert {_attrs(span)["ag2.span.type"] for span in spans} == {"agent", "llm", "tool", "usage"}
        for span in spans:
            assert _attrs(span) == IsPartialDict(extra), span.name

    async def test_intrinsic_attributes_win_on_collision(self, trace: _Trace) -> None:
        keys = ["ag2.span.type", "gen_ai.operation.name", "gen_ai.agent.name"]
        telemetry = TelemetryMiddleware(
            tracer_provider=trace.provider, agent_name="assistant", span_attributes=dict.fromkeys(keys, "overwritten")
        )
        agent = Agent("assistant", config=TestConfig("Hi!"), middleware=[telemetry])

        await agent.ask("Hi")

        assert _attrs(trace.one("agent")) == IsPartialDict({
            "ag2.span.type": "agent",
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": "assistant",
        })
        assert _attrs(trace.one("llm")) == IsPartialDict({"ag2.span.type": "llm", "gen_ai.operation.name": "chat"})


async def ask_user(context: Context) -> str:
    return await context.input("Approve?", timeout=1)


@pytest.mark.asyncio
class TestHumanInputSpans:
    @pytest.mark.parametrize("capture", [True, False])
    async def test_capture_setting_controls_both_prompt_and_answer(self, trace: _Trace, capture: bool) -> None:
        telemetry = TelemetryMiddleware(
            tracer_provider=trace.provider, capture_content=capture, span_attributes={"team": "test"}
        )
        agent = Agent(
            "test", config=TestConfig(ToolCallEvent("ask_user"), "done"), tools=[ask_user], middleware=[telemetry]
        )
        await agent.ask("Go", hitl_hook=ScriptedHuman("yes"))

        span = trace.one("human_input")
        tool = trace.one("tool")
        assert tool.context is not None
        assert span.parent == tool.context
        attrs = _attrs(span)
        assert attrs["team"] == "test"
        content = {key: value for key, value in attrs.items() if key.startswith("ag2.human_input.")}
        expected = {"ag2.human_input.prompt": "Approve?", "ag2.human_input.response": "yes"}
        assert content == (expected if capture else {})

    async def test_hook_failure_marks_input_and_tool_as_errors(self, trace: _Trace) -> None:
        def unavailable(request: HumanInputRequest) -> str:
            raise ConnectionError("disconnected")

        agent = Agent(
            "test", config=TestConfig(ToolCallEvent("ask_user")), tools=[ask_user], middleware=[trace.middleware]
        )
        with pytest.raises(HumanInputFailedError):
            await agent.ask("Go", hitl_hook=unavailable)

        for kind in ("human_input", "tool"):
            status = trace.one(kind).status
            assert status.status_code == StatusCode.ERROR


@pytest.mark.asyncio
class TestUsageSpans:
    async def test_model_call_and_usage_include_cache_breakdown(self, trace: _Trace) -> None:
        usage = Usage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cache_creation_input_tokens=7,
            cache_creation_extended_input_tokens=4,
            cache_read_input_tokens=3,
        )
        agent = Agent(
            "assistant",
            config=TestConfig(ModelResponse(ModelMessage("Hi!"), usage=usage)),
            middleware=[trace.middleware],
        )

        await agent.ask("Hello")

        counts = {
            "gen_ai.usage.input_tokens": 10,
            "gen_ai.usage.output_tokens": 5,
            "gen_ai.usage.cache_creation_input_tokens": 7,
            "gen_ai.usage.cache_creation_extended_input_tokens": 4,
            "gen_ai.usage.cache_read_input_tokens": 3,
        }
        assert _attrs(trace.one("llm")) == IsPartialDict(counts)
        assert _attrs(trace.one("usage")) == IsPartialDict({
            **counts,
            "ag2.usage.kind": "model_call",
            "ag2.usage.total_tokens": 15,
        })

    @pytest.mark.parametrize(
        ("provider", "model", "usage", "expected"),
        [
            (
                "anthropic",
                "claude-sonnet-5",
                Usage(100, 20, cache_creation_input_tokens=80, cache_read_input_tokens=0),
                {"gen_ai.usage.cache_creation_input_tokens": 80},
            ),
            (
                "anthropic",
                "claude-sonnet-5",
                Usage(100, 20, cache_creation_input_tokens=0, cache_read_input_tokens=75),
                {"gen_ai.usage.cache_read_input_tokens": 75},
            ),
            (
                "google",
                "gemini-3.1-pro-preview",
                Usage(100, 20, thinking_tokens=296),
                {"gen_ai.usage.thinking_tokens": 296},
            ),
            ("google", "gemini-3.1-pro-preview", Usage(100, 20, thinking_tokens=0), {}),
        ],
        ids=["cache-write", "cache-hit", "thinking", "no-thinking"],
    )
    async def test_zero_counts_are_omitted(
        self, trace: _Trace, provider: str, model: str, usage: Usage, expected: dict[str, int]
    ) -> None:
        response = ModelResponse(ModelMessage("Hi!"), provider=provider, model=model, usage=usage)
        agent = Agent("assistant", config=TestConfig(response), middleware=[trace.middleware])

        await agent.ask("Hello")

        for kind in ("llm", "usage"):
            attrs = _attrs(trace.one(kind))
            assert {k: v for k, v in attrs.items() if k.startswith("gen_ai.usage.")} == {
                "gen_ai.usage.input_tokens": 100,
                "gen_ai.usage.output_tokens": 20,
                **expected,
            }

    async def test_extended_cache_writes_without_completion_tokens(self, trace: _Trace) -> None:
        usage = Usage(prompt_tokens=10, cache_creation_input_tokens=7, cache_creation_extended_input_tokens=4)
        response = ModelResponse(ModelMessage("Hi!"), usage=usage)
        agent = Agent("assistant", config=TestConfig(response), middleware=[trace.middleware])

        await agent.ask("Hello")

        for kind in ("llm", "usage"):
            attrs = _attrs(trace.one(kind))
            assert attrs == IsPartialDict({
                "gen_ai.usage.cache_creation_input_tokens": 7,
                "gen_ai.usage.cache_creation_extended_input_tokens": 4,
            })
            assert "gen_ai.usage.output_tokens" not in attrs

    async def test_equal_live_usage_publications_remain_distinct(self, trace: _Trace) -> None:
        event = UsageEvent(Usage(completion_tokens=8), kind="live", label="session")
        agent = Agent("assistant", config=TestConfig(event, event, "Done"), middleware=[trace.middleware])

        await agent.ask("Hello")

        first, second = map(_attrs, trace.spans("usage"))
        assert first["ag2.usage.event_id"] != second["ag2.usage.event_id"]
        for attrs in (first, second):
            assert attrs == IsPartialDict({
                "ag2.usage.kind": "live",
                "ag2.usage.label": "session",
                "gen_ai.usage.output_tokens": 8,
            })
            assert "gen_ai.usage.input_tokens" not in attrs

    async def test_delegated_spend_without_instrumenting_the_worker(self, trace: _Trace) -> None:
        worker = Agent("worker", config=TestConfig(_response(900, 90)))
        coordinator = Agent(
            "coordinator",
            config=TestConfig(
                ToolCallEvent("task_worker", arguments='{"objective": "research X"}'), _response(100, 10)
            ),
            tools=[worker.as_tool(description="Delegate research")],
            middleware=[TelemetryMiddleware(tracer_provider=trace.provider, agent_name="coordinator")],
        )

        await coordinator.ask("Tell me about X")

        usage = [_attrs(span) for span in trace.spans("usage")]
        assert len({attrs["ag2.usage.event_id"] for attrs in usage}) == 2
        assert {attrs["ag2.usage.kind"] for attrs in usage} == {"model_call"}
        assert [(a["gen_ai.usage.input_tokens"], a["gen_ai.usage.output_tokens"]) for a in usage] == IsList(
            (100, 10), (900, 90), check_order=False
        )

    async def test_same_agent_records_each_run_once(self, trace: _Trace) -> None:
        stream = MemoryStream()
        agent = Agent("assistant", config=TestConfig(_response()), middleware=[trace.middleware])

        await agent.ask("first", stream=stream)
        await agent.ask("second", stream=stream)

        assert [_attrs(s)["gen_ai.usage.input_tokens"] for s in trace.spans("usage")] == [10, 10]

    @pytest.mark.parametrize("instrument_second", [True, False], ids=["instrumented", "plain"])
    async def test_shared_stream_does_not_leak_the_first_agents_subscription(
        self, trace: _Trace, instrument_second: bool
    ) -> None:
        stream = MemoryStream()
        first = Agent("assistant", config=TestConfig(_response()), middleware=[trace.middleware])
        middleware = (
            [TelemetryMiddleware(tracer_provider=trace.provider, agent_name="second")] if instrument_second else []
        )
        second = Agent("second", config=TestConfig(_response(20, 2)), middleware=middleware)

        await first.ask("one", stream=stream)
        await second.ask("two", stream=stream)

        expected = [10, 20] if instrument_second else [10]
        usage = [_attrs(s) for s in trace.spans("usage")]
        assert [a["gen_ai.usage.input_tokens"] for a in usage] == expected
        assert [a["ag2.usage.kind"] for a in usage] == ["model_call"] * len(expected)

    async def test_fresh_middleware_per_ask_does_not_accumulate_watchers(self, trace: _Trace) -> None:
        stream = MemoryStream()
        agent = Agent("assistant", config=TestConfig(_response()))

        for _ in range(3):
            await agent.ask("go", stream=stream, middleware=[TelemetryMiddleware(tracer_provider=trace.provider)])

        assert len(trace.spans("usage")) == 3

    async def test_no_telemetry_no_spans(self, trace: _Trace) -> None:
        agent = Agent("assistant", config=TestConfig(_response(10, 5)))

        await agent.ask("Hello")

        assert trace.exporter.get_finished_spans() == ()

    async def test_late_compaction_spend_stays_in_the_turns_trace(self, trace: _Trace) -> None:
        # Agent-level compaction reports usage after the telemetry passed to ask has closed its turn.
        stream = MemoryStream()
        await stream.history.replace([ModelRequest([TextInput("Paris?")]), ModelResponse(ModelMessage("France"))])
        agent = Agent(
            "assistant", config=TestConfig(_response()), plugins=[_compaction(TestConfig(_response(500, 50)))]
        )

        await agent.ask("And Tokyo?", stream=stream, middleware=[trace.middleware])

        current, late = trace.spans("usage")
        assert _attrs(current)["ag2.usage.kind"] == "model_call"
        assert _attrs(late) == IsPartialDict({"ag2.usage.kind": "compaction", "gen_ai.usage.input_tokens": 500})
        turn = trace.one("agent")
        assert turn.context is not None
        assert late.parent == turn.context
        spans = trace.exporter.get_finished_spans()
        assert spans.index(turn) < spans.index(late)
        for span in spans:
            assert span.context is not None
            assert span.context.trace_id == turn.context.trace_id


def _compaction(summarizer: TestConfig) -> KnowledgePlugin:
    return KnowledgePlugin(
        store=MemoryKnowledgeStore(),
        compact=SummarizeCompact(target=1, config=summarizer),
        compact_trigger=CompactTrigger(max_events=2),
        expose_tool=False,
        write_event_log=False,
    )


class _Report(BaseModel):
    city: str
    temp_c: int


async def _record_result(
    trace: _Trace, result: object, middleware: TelemetryMiddleware | None = None
) -> dict[str, object]:
    def report() -> object:
        return result

    agent = Agent(
        "assistant",
        config=TestConfig(ToolCallEvent("report", id="call_1"), "Done"),
        tools=[report],
        middleware=[middleware or trace.middleware],
    )
    await agent.ask("Report")
    return _attrs(trace.one("tool"))


def test_describe_reports_tool_result_cap() -> None:
    assert TelemetryMiddleware().describe().config["max_tool_result_chars"] == MAX_TOOL_RESULT_CHARS
    assert TelemetryMiddleware(max_tool_result_chars=None).describe().config["max_tool_result_chars"] is None


@pytest.mark.asyncio
class TestToolSpans:
    @pytest.mark.parametrize("explicit_capture", [True, False], ids=["explicit", "default"])
    async def test_function_call_metadata_and_content(self, trace: _Trace, explicit_capture: bool) -> None:
        def greet(name: str) -> str:
            return f"Hello {name}"

        call = ToolCallEvent("greet", id="call_1", arguments='{"name": "World"}')
        telemetry = (
            TelemetryMiddleware(tracer_provider=trace.provider, capture_content=True)
            if explicit_capture
            else trace.middleware
        )
        agent = Agent("assistant", config=TestConfig(call, "Done"), tools=[greet], middleware=[telemetry])

        await agent.ask("Greet")

        span = trace.one("tool")
        assert span.name == "execute_tool greet"
        assert _attrs(span) == IsPartialDict({
            "gen_ai.tool.name": "greet",
            "gen_ai.tool.call.id": "call_1",
            "gen_ai.tool.type": "function",
            "gen_ai.tool.call.arguments": '{"name": "World"}',
            "gen_ai.tool.call.result": "Hello World",
        })

    @pytest.mark.parametrize(
        ("result", "expected"),
        [
            (
                {"city": "Oslo", "temp_c": 12, "conditions": ["cloud", "rain"]},
                {"city": "Oslo", "temp_c": 12, "conditions": ["cloud", "rain"]},
            ),
            (_Report(city="Oslo", temp_c=12), {"city": "Oslo", "temp_c": 12}),
        ],
        ids=["dict", "pydantic"],
    )
    async def test_structured_result_as_json(self, trace: _Trace, result: object, expected: dict[str, object]) -> None:
        attrs = await _record_result(trace, result)

        recorded = attrs["gen_ai.tool.call.result"]
        assert isinstance(recorded, str)
        assert json.loads(recorded) == expected

    @pytest.mark.parametrize(
        ("result", "expected"),
        [
            ("Hello World", "Hello World"),
            (ToolResult("headline", {"rows": 2}, "footnote"), 'headline\n{"rows": 2}\nfootnote'),
            (
                ToolResult("the chart", ImageInput(data=b"\x89PNG", media_type="image/png"), FileIdInput("file-abc")),
                "the chart",
            ),
            (ToolResult(ImageInput("https://example.com/chart.png")), "https://example.com/chart.png"),
        ],
        ids=["verbatim", "all-parts", "omit-binary-and-file", "url"],
    )
    async def test_text_rendering(self, trace: _Trace, result: object, expected: str) -> None:
        attrs = await _record_result(trace, result)

        assert attrs["gen_ai.tool.call.result"] == expected
        assert "ag2.tool.call.result.truncated" not in attrs

    async def test_omit_structured_result_without_capture(self, trace: _Trace) -> None:
        telemetry = TelemetryMiddleware(tracer_provider=trace.provider, capture_content=False)
        attrs = await _record_result(trace, {"city": "Oslo"}, telemetry)

        assert "gen_ai.tool.call.result" not in attrs
        assert "ag2.tool.call.result.truncated" not in attrs

    async def test_default_cap_truncates_and_flags_oversized_result(self, trace: _Trace) -> None:
        attrs = await _record_result(trace, {"rows": ["x" * 100] * 500})

        recorded = attrs["gen_ai.tool.call.result"]
        assert isinstance(recorded, str)
        assert len(recorded) == MAX_TOOL_RESULT_CHARS
        assert recorded.endswith("...[truncated]")
        assert attrs["ag2.tool.call.result.truncated"] is True

    async def test_larger_cap_retains_the_full_json(self, trace: _Trace) -> None:
        result = {"rows": ["x" * 100] * 500}
        telemetry = TelemetryMiddleware(tracer_provider=trace.provider, max_tool_result_chars=100_000)
        attrs = await _record_result(trace, result, telemetry)

        recorded = attrs["gen_ai.tool.call.result"]
        assert isinstance(recorded, str)
        assert len(recorded) > MAX_TOOL_RESULT_CHARS
        assert json.loads(recorded) == result
        assert "ag2.tool.call.result.truncated" not in attrs

    async def test_none_disables_truncation(self, trace: _Trace) -> None:
        result = "y" * (MAX_TOOL_RESULT_CHARS * 3)
        telemetry = TelemetryMiddleware(tracer_provider=trace.provider, max_tool_result_chars=None)
        attrs = await _record_result(trace, result, telemetry)

        assert attrs["gen_ai.tool.call.result"] == result
        assert "ag2.tool.call.result.truncated" not in attrs

    async def test_tool_error_marks_span_error(self, trace: _Trace) -> None:
        def fail_tool() -> str:
            raise ValueError("something went wrong")

        agent = Agent(
            "assistant",
            config=TestConfig(ToolCallEvent("fail_tool"), "Done"),
            tools=[fail_tool],
            middleware=[trace.middleware],
        )

        with pytest.raises(ValueError, match="something went wrong"):
            await agent.ask("Do it")

        status = trace.one("tool").status
        assert status.status_code == StatusCode.ERROR

    async def test_tool_span_carries_only_subagent_outcome_metadata(self, trace: _Trace) -> None:
        attrs = await _record_result(
            trace,
            ToolResult(
                "ok",
                metadata={
                    "ag2.subagent.name": "worker",
                    "ag2.subagent.status": "completed",
                    "secret_token": "do-not-export",
                    "nested": {"a": 1},
                },
            ),
        )

        assert attrs == IsPartialDict({"ag2.subagent.name": "worker", "ag2.subagent.status": "completed"})
        assert "secret_token" not in attrs
        assert "nested" not in attrs
        assert all("do-not-export" not in span.to_json() for span in trace.exporter.get_finished_spans())

    @pytest.mark.parametrize(
        ("capture_content", "max_chars"),
        [(False, MAX_TOOL_RESULT_CHARS), (True, 24)],
        ids=["capture_content_false", "truncated_result"],
    )
    async def test_subagent_outcome_survives_disabled_content_capture_and_truncation(
        self, trace: _Trace, capture_content: bool, max_chars: int
    ) -> None:
        """Sub-agent outcome attributes remain on the tool span even without content capture or when truncated."""
        worker = Agent("analyst", config=TestConfig(RuntimeError("rate limit " + ("x" * 200))))
        parent = Agent(
            "coordinator",
            config=TestConfig(
                ToolCallEvent(name="delegate_research", arguments='{"objective": "check"}'),
                "fallback",
            ),
            tools=[worker.as_tool(description="Research", name="delegate_research")],
            middleware=[
                TelemetryMiddleware(
                    tracer_provider=trace.provider,
                    agent_name="coordinator",
                    capture_content=capture_content,
                    max_tool_result_chars=max_chars,
                )
            ],
        )

        await parent.ask("Go")

        span = trace.one("tool")
        assert span.status.status_code != StatusCode.ERROR
        attrs = _attrs(span)
        assert attrs == IsPartialDict({"ag2.subagent.name": "analyst", "ag2.subagent.status": "failed"})
        if not capture_content:
            assert "gen_ai.tool.call.result" not in attrs
        else:
            assert attrs["ag2.tool.call.result.truncated"] is True
            recorded = attrs["gen_ai.tool.call.result"]
            assert isinstance(recorded, str)
            assert recorded.endswith("...[truncated]")

    async def test_rejected_delegation_arguments_stay_tool_error_without_subagent_attrs(self, trace: _Trace) -> None:
        """Validation failure on a delegation tool records an ERROR span with no sub-agent outcome."""
        worker = Agent("analyst", config=TestConfig("never called"))
        parent = Agent(
            "coordinator",
            config=TestConfig(
                ToolCallEvent(name="task_analyst", arguments="{}"),
                "recovered",
                raise_tool_errors=False,
            ),
            tools=[worker.as_tool(description="Research")],
            middleware=[TelemetryMiddleware(tracer_provider=trace.provider, agent_name="coordinator")],
        )

        await parent.ask("Go")

        span = trace.one("tool")
        assert span.status.status_code == StatusCode.ERROR
        attrs = _attrs(span)
        assert "ag2.subagent.name" not in attrs
        assert "ag2.subagent.status" not in attrs


def get_weather(city: str) -> str:
    return f"15°C and partly cloudy in {city}"


class _UnserializableInput(TextInput):
    def to_api(self) -> dict[str, object]:
        raise RuntimeError("cannot serialize this input")


@pytest.mark.asyncio
class TestMessageCapture:
    async def test_explicit_capture_includes_both_messages(self, trace: _Trace) -> None:
        telemetry = TelemetryMiddleware(tracer_provider=trace.provider, capture_content=True)
        agent = Agent("assistant", config=TestConfig("Hello!"), middleware=[telemetry])

        await agent.ask("Hi")

        span = trace.one("llm")
        assert _messages(span) == [{"content": "Hi", "role": "user"}]
        assert _messages(span, "output") == [{"content": "Hello!", "role": "assistant"}]

    async def test_captures_text_but_not_binary_user_input(self, trace: _Trace) -> None:
        agent = Agent("assistant", config=TestConfig("A picture."), middleware=[trace.middleware])

        await agent.ask("Describe this", ImageInput(data=b"\x89PNG", media_type="image/png"))

        span = trace.one("llm")
        assert _messages(span) == [{"content": "Describe this", "role": "user"}]
        assert _messages(span, "output") == [{"content": "A picture.", "role": "assistant"}]

    @pytest.mark.parametrize("with_tool", [False, True], ids=["text", "tool-call"])
    async def test_disabled_capture_omits_messages_and_tool_content(self, trace: _Trace, with_tool: bool) -> None:
        call = ToolCallEvent("get_weather", id="call_1", arguments='{"city": "NYC"}')
        config = TestConfig(call, "Done") if with_tool else TestConfig("Secret response")
        telemetry = TelemetryMiddleware(tracer_provider=trace.provider, capture_content=False)
        agent = Agent("assistant", config=config, tools=[get_weather], middleware=[telemetry])

        await agent.ask("Secret question")

        spans = trace.spans("llm")
        assert len(spans) == (2 if with_tool else 1)
        for span in spans:
            assert "gen_ai.input.messages" not in _attrs(span)
            assert "gen_ai.output.messages" not in _attrs(span)
        if with_tool:
            tool = trace.one("tool")
            assert tool.name == "execute_tool get_weather"
            attrs = _attrs(tool)
            assert attrs == IsPartialDict({"gen_ai.tool.name": "get_weather", "gen_ai.tool.call.id": "call_1"})
            assert "gen_ai.tool.call.arguments" not in attrs
            assert "gen_ai.tool.call.result" not in attrs

    async def test_tool_call_output_and_full_replayed_input(self, trace: _Trace) -> None:
        question = "What's the weather in Paris?"
        answer = "It's 15°C and partly cloudy in Paris."
        call = ToolCallEvent("get_weather", id="call_abc", arguments='{"city": "Paris"}')
        config = TrackingConfig(TestConfig(call, answer))
        agent = Agent("assistant", config=config, tools=[get_weather], middleware=[trace.middleware])

        await agent.ask(question)

        first, second = trace.spans("llm")
        user = {"content": question, "role": "user"}
        assistant = {
            "content": None,
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {"arguments": '{"city": "Paris"}', "name": "get_weather"},
                },
            ],
        }
        assert _messages(first) == [user]
        assert _messages(first, "output") == [assistant]
        result = "15°C and partly cloudy in Paris"
        initial, follow_up = config.calls
        assert initial.input_texts == (question,)
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, result)])
        assert _messages(second) == [user, assistant, {"role": "tool", "tool_call_id": "call_abc", "content": result}]
        assert _messages(second, "output") == [{"content": answer, "role": "assistant"}]

    async def test_parallel_results_are_paired_with_their_calls(self, trace: _Trace) -> None:
        gate = Gate()

        async def get_weather(city: str) -> str:
            await gate.pause()
            return f"18°C in {city}"

        async def get_current_time(timezone: str) -> str:
            await gate.pause()
            return f"22:15 in {timezone}"

        calls = [
            ToolCallEvent("get_weather", id="call_w", arguments='{"city": "Paris"}'),
            ToolCallEvent("get_current_time", id="call_t", arguments='{"timezone": "Asia/Tokyo"}'),
        ]
        agent = Agent(
            "assistant",
            config=TestConfig(calls, "Done"),
            tools=[get_weather, get_current_time],
            middleware=[trace.middleware],
        )
        question = "Weather in Paris and time in Tokyo?"

        async with asyncio.TaskGroup() as group:
            group.create_task(agent.ask(question))
            await gate.wait_until_running(2)
            gate.release()

        first, second = trace.spans("llm")
        assistant = {"role": "assistant", "content": None, "tool_calls": [call.to_api() for call in calls]}
        assert _messages(first, "output") == [assistant]
        user, replayed, *results = _messages(second)
        assert user == {"role": "user", "content": question}
        assert replayed == assistant
        assert results == IsList(
            {"role": "tool", "tool_call_id": "call_w", "content": "18°C in Paris"},
            {"role": "tool", "tool_call_id": "call_t", "content": "22:15 in Asia/Tokyo"},
            check_order=False,
        )

    async def test_tool_result_cap_applies_to_replayed_input(self, trace: _Trace) -> None:
        telemetry = TelemetryMiddleware(tracer_provider=trace.provider, max_tool_result_chars=40)
        await _record_result(trace, "x" * 200, telemetry)

        _, second = trace.spans("llm")
        marker = "...[truncated]"
        assert _messages(second)[-1] == {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": "x" * (40 - len(marker)) + marker,
        }

    async def test_malformed_tool_arguments_are_preserved_without_breaking_the_turn(self, trace: _Trace) -> None:
        call = ToolCallEvent("get_weather", id="c1", arguments='{"city": ')
        agent = Agent(
            "assistant",
            config=TestConfig(call, "Recovered", raise_tool_errors=False),
            tools=[get_weather],
            middleware=[trace.middleware],
        )

        reply = await agent.ask("Weather?")

        assert await reply.content() == "Recovered"
        first, _ = trace.spans("llm")
        assert _messages(first, "output") == [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": '}}
                ],
            }
        ]

    async def test_failed_input_capture_does_not_lose_the_reply(self, trace: _Trace) -> None:
        agent = Agent("assistant", config=TestConfig("Hello!"), middleware=[trace.middleware])

        reply = await agent.ask(_UnserializableInput("Hi"))

        assert await reply.content() == "Hello!"
        span = trace.one("llm")
        assert "gen_ai.input.messages" not in _attrs(span)
        assert _messages(span, "output") == [{"role": "assistant", "content": "Hello!"}]

    async def test_compacted_history_reaches_the_third_chat(self, trace: _Trace) -> None:
        summary = "Earlier: the user asked about Paris."
        agent = Agent(
            "assistant",
            config=TestConfig("First answer", "Second answer", "Third answer", persistent=True),
            plugins=[_compaction(TestConfig(summary))],
            middleware=[trace.middleware],
        )

        reply = await agent.ask("What about Paris?")
        reply = await reply.ask("And Tokyo?")
        await reply.ask("And Berlin?")

        _, _, third = trace.spans("llm")
        assert {"role": "user", "content": f"[Summary of earlier conversation]\n{summary}"} in _messages(third)


async def _replay(trace: _Trace, *events: BaseEvent) -> list[dict[str, object]]:
    """Replay persisted history as-is, including partial writes, without adding user text."""
    stream = MemoryStream()
    await stream.history.replace(events)
    agent = Agent("assistant", config=TestConfig("Done", raise_tool_errors=False), middleware=[trace.middleware])
    await agent.ask(stream=stream)
    return _messages(trace.one("llm"))


@pytest.mark.asyncio
class TestReplayedHistory:
    @pytest.mark.parametrize("wrapped", [False, True], ids=["loose", "wrapped"])
    async def test_tool_error_includes_the_traceback(self, trace: _Trace, wrapped: bool) -> None:
        call = ToolCallEvent("get_weather", id="call_1", arguments='{"city": "Tokyo"}')
        error = ToolErrorEvent.from_call(call, RuntimeError("boom"))
        messages = await _replay(
            trace,
            ModelRequest([TextInput("And Tokyo?")]),
            ModelResponse(tool_calls=ToolCallsEvent([call])),
            ToolResultsEvent([error]) if wrapped else error,
        )

        assert messages == [
            {"content": "And Tokyo?", "role": "user"},
            {"content": None, "role": "assistant", "tool_calls": [call.to_api()]},
            {"role": "tool", "tool_call_id": "call_1", "content": IsStr(regex=r"(?s).*RuntimeError: boom.*")},
        ]

    @pytest.mark.parametrize("wrapped", [False, True], ids=["loose-only", "loose-and-wrapped"])
    async def test_result_recorded_once_with_or_without_wrapper(self, trace: _Trace, wrapped: bool) -> None:
        call = ToolCallEvent("get_weather", id="call_1", arguments='{"city": "Tokyo"}')
        result = ToolResultEvent.from_call(call, "22°C in Tokyo")
        history: list[BaseEvent] = [
            ModelRequest([TextInput("Tokyo?")]),
            ModelResponse(tool_calls=ToolCallsEvent([call])),
            result,
        ]
        if wrapped:
            history.append(ToolResultsEvent([result]))

        assert await _replay(trace, *history) == [
            {"role": "user", "content": "Tokyo?"},
            {"role": "assistant", "content": None, "tool_calls": [call.to_api()]},
            {"role": "tool", "tool_call_id": "call_1", "content": "22°C in Tokyo"},
        ]

    async def test_omit_idless_loose_result(self, trace: _Trace) -> None:
        orphan = ToolResultEvent(parent_id="", name="get_weather", result=ToolResult("orphaned"))

        assert await _replay(trace, ModelRequest([TextInput("Hi")]), orphan) == [{"content": "Hi", "role": "user"}]

    async def test_keep_wrapped_result_without_matching_call(self, trace: _Trace) -> None:
        orphan = ToolResultEvent(parent_id="gone", name="get_weather", result=ToolResult("stale"))

        assert await _replay(trace, ModelRequest([TextInput("Hi")]), ToolResultsEvent([orphan])) == [
            {"content": "Hi", "role": "user"},
            {"role": "tool", "tool_call_id": "gone", "content": "stale"},
        ]

    @pytest.mark.parametrize("content", ["Checking...", None], ids=["text-and-call", "call-only"])
    async def test_keep_call_without_result(self, trace: _Trace, content: str | None) -> None:
        call = ToolCallEvent("get_weather", id="call_1")
        response = ModelResponse(ModelMessage(content) if content else None, tool_calls=ToolCallsEvent([call]))

        assert await _replay(trace, ModelRequest([TextInput("Hi")]), response) == [
            {"content": "Hi", "role": "user"},
            {
                "content": content,
                "role": "assistant",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"arguments": "{}", "name": "get_weather"}}
                ],
            },
        ]

    async def test_server_side_tool_call_and_result(self, trace: _Trace) -> None:
        call = BuiltinToolCallEvent("web_search", id="ws_1", arguments='{"q": "Paris"}')
        result = BuiltinToolResultEvent.from_call(call, "Paris is in France")

        assert await _replay(trace, ModelRequest([TextInput("Paris?")]), call, result) == [
            {"content": "Paris?", "role": "user"},
            {"content": None, "role": "assistant", "tool_calls": [call.to_api()]},
            {"role": "tool", "tool_call_id": "ws_1", "content": "Paris is in France"},
        ]

    async def test_summary_is_a_synthetic_user_message(self, trace: _Trace) -> None:
        summary = CompactionSummary(summary="The user asked about Paris.", event_count=4)

        assert await _replay(trace, summary, ModelRequest([TextInput("And Tokyo?")])) == [
            {"role": "user", "content": "[Summary of earlier conversation]\nThe user asked about Paris."},
            {"content": "And Tokyo?", "role": "user"},
        ]
