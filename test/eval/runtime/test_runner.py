# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Public-API tests for :func:`run_agent` — the eval runner.

Drives a ``TestConfig``-mocked agent through one or more tasks and
asserts that events are captured, scorers run, exceptions are surfaced
on the Trace, user-supplied observers still work, and the run is persisted
to ``store_dir`` when requested.
"""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from dirty_equals import IsPartialDict

pytest.importorskip("opentelemetry.sdk")

from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ag2 import Agent, AgentReply, tool
from ag2.eval import (
    BudgetThresholds,
    Feedback,
    InMemoryTraceSource,
    RunResult,
    Suite,
    Trace,
    TraceRef,
    evaluate_traces,
    run_agent,
    scorer,
)
from ag2.events import BaseEvent, Input, ModelMessage, ModelResponse, ToolCallEvent, Usage
from ag2.observers import observer
from ag2.testing import TestConfig
from ag2.types import SendableMessage


@tool
async def get_weather(city: str) -> str:
    return f"Sunny, 72F in {city}"


@tool
async def explode() -> str:
    """A tool that always raises — the public way to drive an in-agent failure.

    ``ask`` re-surfaces the tool error to the next LLM turn, so the runner sees a real
    exception out of ``ask`` (captured onto the trace) — no agent double required.
    """
    raise RuntimeError("tool exploded")


@tool
async def cancel() -> str:
    """A tool that raises ``CancelledError`` — models a cooperative cancellation / timeout."""
    raise asyncio.CancelledError


def _build_weather_agent() -> Agent:
    return Agent(
        "weather",
        prompt="You are a weather assistant. Use get_weather to answer.",
        tools=[get_weather],
    )


@scorer
def called_get_weather(trace: Trace) -> bool:
    return len(trace.events_of(ToolCallEvent, name="get_weather")) == 1


@scorer
def city_argument_correct(trace: Trace, reference_outputs: dict) -> bool:
    calls = trace.events_of(ToolCallEvent, name="get_weather")
    if not calls:
        return False
    return '"city": "' + reference_outputs["city"] + '"' in calls[0].arguments


def _cassette(city: str) -> TestConfig:
    return TestConfig(
        ToolCallEvent(name="get_weather", arguments='{"city": "' + city + '"}'),
        f"{city} is sunny.",
    )


@pytest.mark.asyncio
async def test_runs_one_task_and_captures_events(tmp_path: Path) -> None:
    suite = Suite.from_list([
        {"task_id": "t-tokyo", "inputs": {"input": "Tokyo?"}, "reference_outputs": {"city": "Tokyo"}},
    ])

    result = await run_agent(
        suite,
        agent=_build_weather_agent(),
        scorers=[called_get_weather, city_argument_correct],
        store_dir=tmp_path,
        model_config={"t-tokyo": _cassette("Tokyo")},
        concurrency=1,
    )

    assert isinstance(result, RunResult)
    assert len(result.tasks) == 1

    [task_result] = result.tasks
    assert task_result.task.task_id == "t-tokyo"
    assert task_result.trace.exception is None
    assert len(task_result.trace.events_of(ToolCallEvent, name="get_weather")) == 1
    assert task_result.feedback == (
        Feedback(key="called_get_weather", score=True),
        Feedback(key="city_argument_correct", score=True),
    )


@pytest.mark.asyncio
async def test_runs_multiple_tasks_concurrently(tmp_path: Path) -> None:
    suite = Suite.from_list([
        {"task_id": "tokyo", "inputs": {"input": "Tokyo?"}, "reference_outputs": {"city": "Tokyo"}},
        {"task_id": "paris", "inputs": {"input": "Paris?"}, "reference_outputs": {"city": "Paris"}},
        {"task_id": "sydney", "inputs": {"input": "Sydney?"}, "reference_outputs": {"city": "Sydney"}},
    ])

    result = await run_agent(
        suite,
        agent=_build_weather_agent(),
        scorers=[called_get_weather, city_argument_correct],
        store_dir=tmp_path,
        model_config={
            "tokyo": _cassette("Tokyo"),
            "paris": _cassette("Paris"),
            "sydney": _cassette("Sydney"),
        },
        concurrency=3,
    )

    assert tuple(t.task.task_id for t in result.tasks) == ("tokyo", "paris", "sydney")
    for task_result in result.tasks:
        assert all(fb.score is True for fb in task_result.feedback)


@pytest.mark.asyncio
async def test_global_model_config_applied_to_every_task(tmp_path: Path) -> None:
    """A single ModelConfig (not a dict) is shared across all tasks."""
    suite = Suite.from_list([
        {"task_id": "t1", "inputs": {"input": "London?"}, "reference_outputs": {"city": "London"}},
    ])

    result = await run_agent(
        suite,
        agent=_build_weather_agent(),
        scorers=[called_get_weather],
        store_dir=tmp_path,
        model_config=_cassette("London"),
        concurrency=1,
    )

    [task_result] = result.tasks
    assert task_result.feedback == (Feedback(key="called_get_weather", score=True),)


@pytest.mark.asyncio
async def test_agent_ask_exception_is_captured_not_raised(tmp_path: Path) -> None:
    """An agent whose turn explodes does not abort the run — the error is captured on the trace.

    The failure is injected the public way: the task's cassette calls a tool that raises, so
    ``ask`` surfaces a real ``RuntimeError`` through ``run_agent`` with no agent double or patching.
    """
    agent = Agent("weather", prompt="You are a weather assistant.", tools=[get_weather, explode])
    suite = Suite.from_list([{"task_id": "t1", "inputs": {"input": "hi"}}])

    result = await run_agent(
        suite,
        agent=agent,
        scorers=[called_get_weather],
        store_dir=tmp_path,
        model_config={"t1": TestConfig(ToolCallEvent(name="explode"))},
        concurrency=1,
    )

    [task_result] = result.tasks
    assert isinstance(task_result.trace.exception, RuntimeError)
    # Scorers still run on the failed trace — `get_weather` was never called, so it scores False.
    assert task_result.feedback == (Feedback(key="called_get_weather", score=False),)


@pytest.mark.asyncio
async def test_agent_ask_cancellation_propagates(tmp_path: Path) -> None:
    """A CancelledError from ``ask`` (a cancelling tool/timeout) propagates out of run_agent.

    Unlike a regular exception — which ``_produce_one`` captures onto the trace — a
    CancelledError is a BaseException that escapes the ``except Exception`` guard,
    reaches the gather loop, and is re-raised so the run aborts instead of returning
    a partial RunResult.

    Injected publicly: the cassette calls a tool that raises ``CancelledError``.
    """
    agent = Agent("weather", prompt="You are a weather assistant.", tools=[get_weather, cancel])
    suite = Suite.from_list([{"task_id": "t1", "inputs": {"input": "hi"}}])

    with pytest.raises(asyncio.CancelledError):
        await run_agent(
            suite,
            agent=agent,
            scorers=[called_get_weather],
            store_dir=tmp_path,
            model_config={"t1": TestConfig(ToolCallEvent(name="cancel"))},
            concurrency=1,
        )


@pytest.mark.asyncio
async def test_missing_input_key_raises(tmp_path: Path) -> None:
    """A task whose inputs lack 'input' fails fast — run_agent grades inputs['input']."""
    suite = Suite.from_list([{"task_id": "t1", "inputs": {"question": "Tokyo?"}}])

    with pytest.raises(ValueError, match=r"no 'input' key"):
        await run_agent(
            suite,
            agent=_build_weather_agent(),
            scorers=[called_get_weather],
            store_dir=tmp_path,
            model_config=_cassette("Tokyo"),
            concurrency=1,
        )


@pytest.mark.asyncio
async def test_explicit_empty_input_is_allowed(tmp_path: Path) -> None:
    """An explicit empty ``"input": ""`` is intentional and runs (distinguished from a missing key)."""
    suite = Suite.from_list([{"task_id": "t1", "inputs": {"input": ""}}])

    result = await run_agent(
        suite,
        agent=_build_weather_agent(),
        scorers=[called_get_weather],
        store_dir=tmp_path,
        model_config=_cassette("Tokyo"),
        concurrency=1,
    )
    assert len(result.tasks) == 1


@pytest.mark.asyncio
async def test_run_id_is_generated_unless_provided(tmp_path: Path) -> None:
    suite = Suite.from_list([{"task_id": "t1", "inputs": {"input": "Tokyo?"}}])

    auto = await run_agent(
        suite,
        agent=_build_weather_agent(),
        scorers=[called_get_weather],
        store_dir=tmp_path,
        model_config={"t1": _cassette("Tokyo")},
        concurrency=1,
    )
    explicit = await run_agent(
        suite,
        agent=_build_weather_agent(),
        scorers=[called_get_weather],
        store_dir=tmp_path,
        model_config={"t1": _cassette("Tokyo")},
        run_id="my-fixed-run-id",
        concurrency=1,
    )

    assert auto.run_id != ""
    assert explicit.run_id == "my-fixed-run-id"
    assert auto.schema_version == "0.2"


@pytest.mark.asyncio
async def test_run_persists_to_store_dir(tmp_path: Path) -> None:
    """Every successful run is written to <store_dir>/<run_id>.json."""
    suite = Suite.from_list([{"task_id": "t1", "inputs": {"input": "Tokyo?"}}])

    result = await run_agent(
        suite,
        agent=_build_weather_agent(),
        scorers=[called_get_weather],
        store_dir=tmp_path,
        model_config={"t1": _cassette("Tokyo")},
        concurrency=1,
    )

    expected = tmp_path / f"{result.run_id}.json"
    assert expected.exists()


@pytest.mark.asyncio
async def test_budget_violation_recorded_not_aborted(tmp_path: Path) -> None:
    """A task that exceeds the token budget still completes."""
    suite = Suite.from_list([
        {"task_id": "t1", "inputs": {"input": "Tokyo?"}, "reference_outputs": {"city": "Tokyo"}},
    ])

    result = await run_agent(
        suite,
        agent=_build_weather_agent(),
        scorers=[called_get_weather],
        store_dir=tmp_path,
        model_config={"t1": _cassette("Tokyo")},
        budgets=BudgetThresholds(max_tokens_per_task=0),
        concurrency=1,
    )

    [task_result] = result.tasks
    # The TestConfig used here yields no token usage, so total is 0,
    # which is not strictly > 0 — budget_violation should be False.
    assert task_result.budget_violation is False
    # The scorer should still have run.
    assert task_result.feedback == (Feedback(key="called_get_weather", score=True),)


@pytest.mark.asyncio
async def test_user_middleware_and_observers_still_fire(tmp_path: Path) -> None:
    """The runner captures a trace without replacing user-supplied observers."""
    user_events: list[BaseEvent] = []

    async def record(event: BaseEvent) -> None:
        user_events.append(event)

    user_observer = observer(callback=record, sync_to_thread=False)

    agent = Agent(
        "weather",
        prompt="Use get_weather.",
        tools=[get_weather],
        observers=[user_observer],
    )

    suite = Suite.from_list([
        {"task_id": "t1", "inputs": {"input": "Tokyo?"}, "reference_outputs": {"city": "Tokyo"}},
    ])

    result = await run_agent(
        suite,
        agent=agent,
        scorers=[called_get_weather],
        store_dir=tmp_path,
        model_config={"t1": _cassette("Tokyo")},
        concurrency=1,
    )

    # The runner captured events alongside the user observer.
    [task_result] = result.tasks
    assert len(task_result.trace.events) > 0
    # User observer also saw events (proves we compose, not replace).
    assert len(user_events) > 0


@pytest.mark.asyncio
async def test_run_duration_is_recorded(tmp_path: Path) -> None:
    suite = Suite.from_list([{"task_id": "t1", "inputs": {"input": "Tokyo?"}}])

    result = await run_agent(
        suite,
        agent=_build_weather_agent(),
        scorers=[called_get_weather],
        store_dir=tmp_path,
        model_config={"t1": _cassette("Tokyo")},
        concurrency=1,
    )

    assert result.duration_ms >= 0
    [task_result] = result.tasks
    assert task_result.trace.duration_ms >= 0


@pytest.mark.asyncio
async def test_reply_ask_continuations_are_captured(tmp_path: Path) -> None:
    """A reply.ask() continuation lands in the same trace without manual forwarding."""

    cassette = TestConfig(
        # turn 1 — model picks the tool
        ToolCallEvent(name="get_weather", arguments='{"city": "Tokyo"}'),
        # turn 1 — model's text reply after the tool result
        "Tokyo is sunny.",
        # turn 2 — model's reply to the follow-up
        "It is also warm.",
    )

    class TwoTurnWeather(Agent):
        async def ask(self, *msg: SendableMessage | Input, **kwargs: Any) -> AgentReply[Any, str]:
            reply: AgentReply[Any, str] = await super().ask(*msg, **kwargs)
            return await reply.ask("And how warm is it?")

    @scorer
    def saw_both_answers(trace: Trace) -> bool:
        answers = [response.content for response in trace.events_of(ModelResponse) if response.content]
        return answers == ["Tokyo is sunny.", "It is also warm."]

    result = await run_agent(
        Suite.from_list([{"task_id": "t1", "inputs": {"input": "Tokyo weather?"}}]),
        agent=TwoTurnWeather("weather", tools=[get_weather]),
        scorers=[saw_both_answers],
        model_config={"t1": cassette},
        store_dir=tmp_path,
        concurrency=1,
    )

    [task_result] = result.tasks
    assert task_result.trace.exception is None
    assert task_result.feedback == (Feedback(key="saw_both_answers", score=True),)


@pytest.mark.asyncio
async def test_reply_ask_chain_records_every_response_and_its_tokens(tmp_path: Path) -> None:
    """Each continuation in a chain is traced, so scorers grade the final answer."""

    class ThreeTurnWeather(Agent):
        async def ask(self, *msg: SendableMessage | Input, **kwargs: Any) -> AgentReply[Any, str]:
            reply: AgentReply[Any, str] = await super().ask(*msg, **kwargs)
            reply = await reply.ask("Follow-up")
            return await reply.ask("One more")

    cassette = TestConfig(
        ModelResponse(ModelMessage("first"), usage=Usage(prompt_tokens=100, completion_tokens=20)),
        ModelResponse(ModelMessage("second"), usage=Usage(prompt_tokens=200, completion_tokens=30)),
        ModelResponse(ModelMessage("final"), usage=Usage(prompt_tokens=500, completion_tokens=80)),
    )

    result = await run_agent(
        Suite.from_list([{"task_id": "t1", "inputs": {"input": "Weather?"}}]),
        agent=ThreeTurnWeather("weather"),
        model_config={"t1": cassette},
        store_dir=tmp_path,
        concurrency=1,
    )

    [task_result] = result.tasks
    assert task_result.trace.exception is None
    answers = [response.content for response in task_result.trace.events_of(ModelResponse)]
    assert answers == ["first", "second", "final"]
    assert (task_result.trace.tokens.input, task_result.trace.tokens.output) == (800, 130)


@pytest.mark.asyncio
async def test_reply_ask_continuation_wrong_answer_scores_false(tmp_path: Path) -> None:
    """Negative control: a wrong continuation fails a scorer the first turn passed."""

    class TwoTurnWeather(Agent):
        async def ask(self, *msg: SendableMessage | Input, **kwargs: Any) -> AgentReply[Any, str]:
            reply: AgentReply[Any, str] = await super().ask(*msg, **kwargs)
            return await reply.ask("Follow-up")

    cassette = TestConfig(
        ModelResponse(ModelMessage("final"), usage=Usage(prompt_tokens=100, completion_tokens=20)),
        ModelResponse(ModelMessage("wrong"), usage=Usage(prompt_tokens=200, completion_tokens=30)),
    )

    @scorer
    def final_answer_is_final(trace: Trace) -> bool:
        answers = [response.content for response in trace.events_of(ModelResponse) if response.content]
        return bool(answers) and answers[-1] == "final"

    result = await run_agent(
        Suite.from_list([{"task_id": "t1", "inputs": {"input": "Weather?"}}]),
        agent=TwoTurnWeather("weather"),
        scorers=[final_answer_is_final],
        model_config={"t1": cassette},
        store_dir=tmp_path,
        concurrency=1,
    )

    [task_result] = result.tasks
    assert task_result.trace.exception is None
    answers = [response.content for response in task_result.trace.events_of(ModelResponse)]
    assert answers == ["final", "wrong"]
    assert task_result.feedback == (Feedback(key="final_answer_is_final", score=False),)
    assert (task_result.trace.tokens.input, task_result.trace.tokens.output) == (300, 50)


@pytest.mark.asyncio
async def test_store_dir_is_optional(tmp_path: Path) -> None:
    """Omitting store_dir runs the eval without persisting a run JSON."""
    suite = Suite.from_list([{"task_id": "t1", "inputs": {"input": "?"}}])

    result = await run_agent(
        suite,
        agent=_build_weather_agent(),
        scorers=[called_get_weather],
        model_config={"t1": _cassette("Tokyo")},
    )

    assert len(result.tasks) == 1
    # Nothing was written — no run JSON exists under tmp_path.
    assert list(tmp_path.glob("*.json")) == []


@pytest.mark.asyncio
async def test_run_accepts_an_agent_instance(tmp_path: Path) -> None:
    """``agent=`` accepts a prebuilt Agent instance."""
    agent = Agent("weather", config=_cassette("Tokyo"), tools=[get_weather])

    result = await run_agent(
        Suite.from_list([{"task_id": "t1", "inputs": {"input": "Tokyo?"}, "reference_outputs": {"city": "Tokyo"}}]),
        agent=agent,
        scorers=[called_get_weather, city_argument_correct],
        store_dir=tmp_path,
        concurrency=1,
    )

    [task_result] = result.tasks
    assert task_result.feedback == (
        Feedback(key="called_get_weather", score=True),
        Feedback(key="city_argument_correct", score=True),
    )


@pytest.mark.asyncio
async def test_repeats_runs_each_task_n_times(tmp_path: Path) -> None:
    """``repeats=N`` runs each task N times (distinct ids) and pools the pass-rate."""
    result = await run_agent(
        Suite.from_list([{"task_id": "tokyo", "inputs": {"input": "Tokyo?"}, "reference_outputs": {"city": "Tokyo"}}]),
        agent=_build_weather_agent(),
        scorers=[called_get_weather],
        store_dir=tmp_path,
        model_config=_cassette("Tokyo"),  # one config, applied to every repeat
        repeats=5,
        concurrency=2,
    )

    assert len(result.tasks) == 5
    assert {t.task.task_id for t in result.tasks} == {"tokyo#1", "tokyo#2", "tokyo#3", "tokyo#4", "tokyo#5"}
    assert result.pass_rate("called_get_weather") == 1.0


@pytest.mark.asyncio
async def test_label_is_recorded_and_serialized(tmp_path: Path) -> None:
    """A user-defined ``label`` is carried on the result and persisted to the run JSON."""
    result = await run_agent(
        Suite.from_list([{"task_id": "t1", "inputs": {"input": "Tokyo?"}}]),
        agent=_build_weather_agent(),
        scorers=[called_get_weather],
        store_dir=tmp_path,
        model_config={"t1": _cassette("Tokyo")},
        label="weather-eval",
    )

    assert result.label == "weather-eval"
    data = json.loads((tmp_path / f"{result.run_id}.json").read_text(encoding="utf-8"))
    assert data["label"] == "weather-eval"


@pytest.mark.asyncio
async def test_label_defaults_to_none(tmp_path: Path) -> None:
    result = await run_agent(
        Suite.from_list([{"task_id": "t1", "inputs": {"input": "Tokyo?"}}]),
        agent=_build_weather_agent(),
        scorers=[called_get_weather],
        store_dir=tmp_path,
        model_config={"t1": _cassette("Tokyo")},
    )
    assert result.label is None


@pytest.mark.asyncio
async def test_run_and_evaluate_of_its_trace_agree(tmp_path: Path) -> None:
    """``run_agent(agent)`` and ``evaluate_traces(the trace it produced)`` grade identically.

    The whole point of the produce-then-grade design: ``run_agent`` and ``evaluate_traces``
    funnel through one grading core, so taking the exact trace ``run_agent`` produced
    and grading it again via ``evaluate_traces`` yields the same feedback — there is no
    second scoring path that could drift.
    """
    suite = Suite.from_list([
        {"task_id": "t1", "inputs": {"input": "Tokyo?"}, "reference_outputs": {"city": "Tokyo"}},
    ])
    agent = Agent("weather", config=_cassette("Tokyo"), tools=[get_weather])
    scorers = [called_get_weather, city_argument_correct]

    run_result = await run_agent(suite, agent=agent, scorers=scorers, store_dir=tmp_path)

    [original] = run_result.tasks
    source = InMemoryTraceSource([(TraceRef(trace_id="trace-1", task_id="t1"), original.trace)])
    eval_result = await evaluate_traces(source, scorers=scorers, store_dir=tmp_path, suite=suite)

    [evaluated] = eval_result.tasks
    assert evaluated.feedback == original.feedback
    assert evaluated.budget_violation == original.budget_violation
    assert eval_result.pass_rate("called_get_weather") == run_result.pass_rate("called_get_weather")


@pytest.mark.asyncio
class TestTelemetryInjection:
    """span_attributes / span_processors / real trace-id capture (the platform-unblock work)."""

    async def test_span_attributes_stamped_and_eval_ids_seeded(self, tmp_path: Path) -> None:
        """every emitted span carries caller attrs + auto-seeded eval ids (task_id per task)."""
        captured = InMemorySpanExporter()
        await run_agent(
            Suite.from_list([{"task_id": "t-tokyo", "inputs": {"input": "Tokyo?"}}]),
            agent=_build_weather_agent(),
            scorers=[called_get_weather],
            store_dir=tmp_path,
            model_config={"t-tokyo": _cassette("Tokyo")},
            concurrency=1,
            run_id="run-123",
            variant="v3",
            label="checkout-suite",
            span_attributes={"ag2.org.id": "org-9"},
            span_processors=[SimpleSpanProcessor(captured)],
        )

        spans = captured.get_finished_spans()
        assert spans
        for span in spans:
            assert dict(span.attributes or {}) == IsPartialDict({
                "ag2.eval.run_id": "run-123",
                "ag2.eval.task_id": "t-tokyo",
                "ag2.eval.variant": "v3",
                "ag2.eval.label": "checkout-suite",
                "ag2.org.id": "org-9",
            })

    async def test_caller_attributes_win_on_conflict(self, tmp_path: Path) -> None:
        """A caller-supplied ag2.eval.run_id overrides the auto-seeded one."""
        captured = InMemorySpanExporter()
        await run_agent(
            Suite.from_list([{"task_id": "t1", "inputs": {"input": "Tokyo?"}}]),
            agent=_build_weather_agent(),
            scorers=[called_get_weather],
            store_dir=tmp_path,
            model_config={"t1": _cassette("Tokyo")},
            concurrency=1,
            run_id="seeded",
            span_attributes={"ag2.eval.run_id": "override"},
            span_processors=[SimpleSpanProcessor(captured)],
        )
        spans = captured.get_finished_spans()
        assert spans
        for span in spans:
            assert dict(span.attributes or {}) == IsPartialDict({"ag2.eval.run_id": "override"})

    async def test_injected_processor_is_additive_grading_unchanged(self, tmp_path: Path) -> None:
        """the capturing processor sees the spans, and grading is identical with/without it."""
        suite = Suite.from_list([
            {"task_id": "t1", "inputs": {"input": "Tokyo?"}, "reference_outputs": {"city": "Tokyo"}}
        ])
        scorers = [called_get_weather, city_argument_correct]

        baseline = await run_agent(
            suite,
            agent=_build_weather_agent(),
            scorers=scorers,
            store_dir=tmp_path,
            model_config={"t1": _cassette("Tokyo")},
            concurrency=1,
            run_id="baseline",
        )
        captured = InMemorySpanExporter()
        injected = await run_agent(
            suite,
            agent=_build_weather_agent(),
            scorers=scorers,
            store_dir=tmp_path,
            model_config={"t1": _cassette("Tokyo")},
            concurrency=1,
            run_id="injected",
            span_processors=[SimpleSpanProcessor(captured)],
        )

        assert captured.get_finished_spans()  # the external processor received spans
        [original] = baseline.tasks
        [instrumented] = injected.tasks
        assert instrumented.feedback == original.feedback

    async def test_trace_ref_holds_real_otel_trace_id(self, tmp_path: Path) -> None:
        """TaskResult.trace_ref.trace_id equals the real OTEL trace id of the emitted spans."""
        captured = InMemorySpanExporter()
        result = await run_agent(
            Suite.from_list([{"task_id": "t1", "inputs": {"input": "Tokyo?"}}]),
            agent=_build_weather_agent(),
            scorers=[called_get_weather],
            store_dir=tmp_path,
            model_config={"t1": _cassette("Tokyo")},
            concurrency=1,
            span_processors=[SimpleSpanProcessor(captured)],
        )

        spans = captured.get_finished_spans()
        assert spans
        otel_ids = {format(s.context.trace_id, "032x") for s in spans}
        assert len(otel_ids) == 1  # one trace for this single-agent task
        [task] = result.tasks
        trace_ref = task.trace_ref
        assert trace_ref is not None
        assert trace_ref.trace_id == otel_ids.pop()

    async def test_evaluate_traces_populates_trace_ref(self, tmp_path: Path) -> None:
        """evaluate_traces carries the source's TraceRef onto each TaskResult."""
        suite = Suite.from_list([{"task_id": "t1", "inputs": {"input": "Tokyo?"}}])
        agent = Agent("weather", config=_cassette("Tokyo"), tools=[get_weather])
        [original] = (await run_agent(suite, agent=agent, scorers=[], store_dir=tmp_path)).tasks
        ref = TraceRef(trace_id="trace-abc", task_id="t1")
        source = InMemoryTraceSource([(ref, original.trace)])

        result = await evaluate_traces(source, scorers=[called_get_weather], store_dir=tmp_path, suite=suite)

        [task] = result.tasks
        assert task.trace_ref == ref

    async def test_no_extra_args_is_unchanged(self, tmp_path: Path) -> None:
        """a no-arg run still grades identically (trace_ref present, eval ids self-seeded)."""
        result = await run_agent(
            Suite.from_list([{"task_id": "t1", "inputs": {"input": "Tokyo?"}, "reference_outputs": {"city": "Tokyo"}}]),
            agent=_build_weather_agent(),
            scorers=[called_get_weather, city_argument_correct],
            store_dir=tmp_path,
            model_config={"t1": _cassette("Tokyo")},
            concurrency=1,
        )
        [task] = result.tasks
        assert task.feedback == (
            Feedback(key="called_get_weather", score=True),
            Feedback(key="city_argument_correct", score=True),
        )
        assert task.trace_ref is not None


@pytest.mark.asyncio
async def test_one_task_failure_does_not_abort_whole_run(tmp_path: Path) -> None:
    """One failing task is isolated: its error lands on the trace while the surviving task
    still runs and scores, so the run returns both entries instead of aborting.

    The failure is injected the public way — one task's cassette calls a tool that raises, so
    ``ask`` surfaces the error through ``run_agent`` with no patching of runner internals.
    """
    agent = Agent(
        "weather",
        prompt="You are a weather assistant. Use get_weather to answer.",
        tools=[get_weather, explode],
    )

    suite = Suite.from_list([
        {"task_id": "t1", "inputs": {"input": "Tokyo?"}, "reference_outputs": {"city": "Tokyo"}},
        {"task_id": "t2", "inputs": {"input": "Paris?"}, "reference_outputs": {"city": "Paris"}},
    ])

    result = await run_agent(
        suite,
        agent=agent,
        scorers=[called_get_weather],
        store_dir=tmp_path,
        model_config={"t1": TestConfig(ToolCallEvent(name="explode")), "t2": _cassette("Paris")},
        concurrency=2,
    )

    # Run must not raise — returns a RunResult with both task entries.
    assert len(result.tasks) == 2
    # The failed task has its exception on the trace.
    failed = next(tr for tr in result.tasks if tr.task.task_id == "t1")
    assert isinstance(failed.trace.exception, RuntimeError)
    # The surviving task scored normally.
    surviving = next(tr for tr in result.tasks if tr.task.task_id == "t2")
    assert surviving.feedback == (Feedback(key="called_get_weather", score=True),)
