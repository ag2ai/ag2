# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for failure attribution (deterministic detectors + LLM attributor)."""

import json
from typing import Any

import pytest
from dirty_equals import IsPartialDict

from ag2 import Agent, tool
from ag2.eval import Feedback, InMemoryTraceSource, Scorer, TraceRef, evaluate_traces
from ag2.eval.dataset.task import Task
from ag2.eval.scorers import ERROR_MODES, failure_attribution
from ag2.eval.trace import Trace
from ag2.events import (
    ChildEvent,
    ModelMessage,
    ModelResponse,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolResult,
    ToolResultEvent,
)
from ag2.testing import TestConfig, TrackingConfig
from test._helpers import single_text_input


def _trace(events: list, *, exception: BaseException | None = None) -> Trace:
    return Trace(events=events, exception=exception, duration_ms=0)


async def _attribute(scorer: Scorer, trace: Trace, *, outputs: dict[str, Any] | None = None) -> list[Feedback]:
    return await scorer(
        inputs={"input": "Q?"},
        outputs=outputs or {},
        reference_outputs=None,
        trace=trace,
        task=Task(task_id="t", inputs={}),
    )


@pytest.mark.asyncio()
async def test_crash() -> None:
    [fb] = await _attribute(failure_attribution(), _trace([], exception=ValueError("boom")))
    assert fb.value == "crash"
    assert fb.detail == IsPartialDict({"failed": True})


@pytest.mark.asyncio()
async def test_no_answer() -> None:
    [fb] = await _attribute(failure_attribution(), _trace([ToolCallEvent("t", arguments="{}")]))
    assert fb.value == "no_answer"


@pytest.mark.asyncio()
async def test_tool_failure_records_decisive_step() -> None:
    call = ToolCallEvent("flaky", arguments="{}")
    err = ToolErrorEvent.from_call(call, RuntimeError("kaboom"))
    [fb] = await _attribute(failure_attribution(), _trace([call, err]))
    assert fb.value == "tool_failure"
    assert fb.detail == IsPartialDict({"decisive_step": 1})  # index of the error event


@pytest.mark.asyncio()
@pytest.mark.parametrize(
    ("tool_failed", "final_answer", "expected_mode"),
    [
        (False, None, "no_answer"),
        (True, None, "tool_failure"),
        (False, "", "no_answer"),
        (True, "", "tool_failure"),
        (False, "The answer is 42.", "none"),
        (True, "The answer is 42.", "none"),
    ],
)
async def test_interim_text_does_not_hide_final_answer_state(
    tool_failed: bool, final_answer: str | None, expected_mode: str
) -> None:
    call = ToolCallEvent("lookup", arguments="{}")
    tool_result = (
        ToolErrorEvent.from_call(call, RuntimeError("lookup failed"))
        if tool_failed
        else ToolResultEvent.from_call(call, result="42")
    )
    trace = _trace([
        ModelResponse(message=ModelMessage("I will look that up.")),
        call,
        tool_result,
        ModelResponse(message=ModelMessage(final_answer) if final_answer is not None else None),
    ])

    [fb] = await _attribute(failure_attribution(), trace, outputs={"body": final_answer})

    assert fb.value == expected_mode
    assert fb.detail == IsPartialDict({
        "failed": not bool(final_answer),
        "error_mode": expected_mode,
        "decisive_step": 2 if expected_mode == "tool_failure" else None,
    })


@pytest.mark.asyncio()
async def test_clean_run_without_llm_is_none() -> None:
    [fb] = await _attribute(
        failure_attribution(), _trace([ModelResponse(message=ModelMessage("done"))]), outputs={"body": "done"}
    )
    assert fb.value == "none"
    assert fb.detail == IsPartialDict({"failed": False})


@pytest.mark.asyncio()
async def test_llm_attributor_for_semantic_failure() -> None:
    # no mechanical failure (has an answer) -> defer to the LLM attributor
    config = TestConfig(
        '{"failed": true, "error_mode": "incorrect_answer", "decisive_step": 0, "reasoning": "wrong city"}'
    )
    scorer = failure_attribution(config, key="failure")
    [fb] = await _attribute(scorer, _trace([ModelResponse(message=ModelMessage("Lyon"))]), outputs={"body": "Lyon"})
    assert fb.value == "incorrect_answer"
    assert fb.detail == IsPartialDict({"failed": True, "decisive_step": 0})


@pytest.mark.asyncio()
async def test_failure_mode_distribution_via_value_counts(tmp_path) -> None:
    crash = _trace([], exception=ValueError("x"))
    clean = _trace([ModelResponse(message=ModelMessage("ok"))])
    source = InMemoryTraceSource([(TraceRef("t1", task_id="t1"), crash), (TraceRef("t2", task_id="t2"), clean)])

    result = await evaluate_traces(source, scorers=[failure_attribution(key="failure")], store_dir=tmp_path)

    assert result.value_counts("failure") == {"crash": 1, "none": 1}


def test_subagent_failure_is_in_error_modes() -> None:
    assert "subagent_failure" in ERROR_MODES


@pytest.mark.asyncio()
async def test_subagent_failure_reports_worker_name_and_decisive_step() -> None:
    ok_call = ToolCallEvent("task_helper", arguments='{"objective": "prep"}')
    ok_res = ToolResultEvent.from_call(
        ok_call,
        ToolResult("ready", metadata={"ag2.subagent.name": "helper", "ag2.subagent.status": "completed"}),
    )
    call = ToolCallEvent("custom_research", arguments='{"objective": "dig"}')
    failed = ToolResultEvent.from_call(
        call,
        ToolResult(
            "Sub-task 'researcher' failed: 429 rate limit",
            metadata={"ag2.subagent.name": "researcher", "ag2.subagent.status": "failed"},
        ),
    )
    trace = _trace([ok_call, ok_res, call, failed, ModelResponse(message=None)])

    [fb] = await _attribute(failure_attribution(agent_name="coordinator"), trace)

    assert fb.value == "subagent_failure"
    assert fb.detail == IsPartialDict({
        "failed": True,
        "error_mode": "subagent_failure",
        "decisive_step": 3,
        "responsible_agent": "researcher",
    })
    assert "researcher" in (fb.comment or "")


@pytest.mark.asyncio()
async def test_subagent_failure_without_worker_name_falls_back_cleanly() -> None:
    call = ToolCallEvent("custom_research", arguments="{}")
    failed = ToolResultEvent.from_call(
        call,
        ToolResult("", metadata={"ag2.subagent.name": "", "ag2.subagent.status": "failed"}),
    )
    [fb] = await _attribute(failure_attribution(agent_name="coordinator"), _trace([call, failed]))

    assert fb.value == "subagent_failure"
    assert fb.detail == IsPartialDict({"decisive_step": 1, "responsible_agent": "coordinator"})
    assert "custom_research" in (fb.comment or "")


@pytest.mark.asyncio()
async def test_mixed_tool_error_and_subagent_failure_picks_earliest_step() -> None:
    sub_call = ToolCallEvent("delegate", arguments="{}")
    sub_fail = ToolResultEvent.from_call(
        sub_call,
        ToolResult("failed", metadata={"ag2.subagent.name": "worker", "ag2.subagent.status": "failed"}),
    )
    tool_call = ToolCallEvent("plain", arguments="{}")
    tool_err = ToolErrorEvent.from_call(tool_call, RuntimeError("boom"))

    [sub_first] = await _attribute(failure_attribution(), _trace([sub_call, sub_fail, tool_call, tool_err]))
    assert sub_first.value == "subagent_failure"
    assert sub_first.detail == IsPartialDict({"decisive_step": 1, "responsible_agent": "worker"})

    [tool_first] = await _attribute(failure_attribution(), _trace([tool_call, tool_err, sub_call, sub_fail]))
    assert tool_first.value == "tool_failure"
    assert tool_first.detail == IsPartialDict({"decisive_step": 1})


@tool
async def lookup(internal_note: str) -> str:
    raise RuntimeError("private lookup error")


@pytest.mark.asyncio
async def test_attributor_sees_parent_result_but_not_worker_internals() -> None:
    call = ToolCallEvent("lookup", arguments='{"internal_note":"CHILD_ONLY_MARKER"}')
    worker = Agent(
        "worker",
        config=TestConfig(
            ModelResponse(ModelMessage("private plan"), tool_calls=ToolCallsEvent([call])),
            RuntimeError("quota exhausted"),
            raise_tool_errors=False,
        ),
        tools=[lookup],
    )
    lead = Agent(
        "lead",
        config=TestConfig(ToolCallEvent("task_worker", arguments='{"objective":"go"}'), "Recovered"),
        tools=[worker.as_tool(description="Research")],
    )
    reply = await lead.ask("Go")
    trace = _trace(list(await reply.history.get_events()))
    assert trace.events_of(ToolCallEvent, name="lookup") == (call,)
    assert trace.events_of(ToolErrorEvent, name="lookup")
    assert "private plan" in [response.content for response in trace.events_of(ModelResponse)]
    judge = TrackingConfig(TestConfig('{"failed":false,"error_mode":"none","decisive_step":-1,"reasoning":"ok"}'))

    child_step = next(
        i
        for i, event in enumerate(trace.events)
        if isinstance(event, ChildEvent) and isinstance(event.inner, ModelResponse)
    )
    partial = _trace(list(trace.events[: child_step + 1]))
    source = InMemoryTraceSource([(TraceRef("complete"), trace), (TraceRef("partial"), partial)])
    run = await evaluate_traces(source, scorers=[failure_attribution(judge)], store_dir=None)

    assert run.value_counts("failure") == {"none": 1, "no_answer": 1}
    [judge_call] = judge.calls
    prompt = single_text_input(judge_call)
    assert "sub-agent 'worker' failed" in prompt.content
    assert "quota exhausted" in prompt.content
    assert "CHILD_ONLY_MARKER" not in prompt.content
    assert "private plan" not in prompt.content
    assert "private lookup error" not in prompt.content


@pytest.mark.asyncio
@pytest.mark.parametrize(("failed", "mode", "expected"), [(False, "subagent_failure", "none"), (True, "none", "other")])
async def test_contradictory_judgment_does_not_blame_worker(failed: bool, mode: str, expected: str) -> None:
    call = ToolCallEvent("research")
    result = ToolResultEvent.from_call(
        call, ToolResult("outage", metadata={"ag2.subagent.status": "failed", "ag2.subagent.name": "worker"})
    )
    trace = _trace([call, result, ModelResponse(ModelMessage("Recovered"))])
    verdict = {"failed": failed, "error_mode": mode, "decisive_step": 1, "reasoning": "inconsistent"}
    judge = TestConfig(json.dumps(verdict))
    [fb] = await _attribute(failure_attribution(judge, agent_name="lead"), trace)

    assert fb.value == expected
    assert fb.detail == IsPartialDict({"failed": failed, "responsible_agent": "lead", "decisive_step": None})


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_error", [False, True])
async def test_judge_tool_failure_requires_an_actual_tool_error(tool_error: bool) -> None:
    call = ToolCallEvent("research")
    cancelled = ToolResult("stopped", metadata={"ag2.subagent.status": "cancelled"})
    event = (
        ToolErrorEvent.from_call(call, RuntimeError("bad args"))
        if tool_error
        else ToolResultEvent.from_call(call, cancelled)
    )
    trace = _trace([call, event, ModelResponse(ModelMessage("Recovered"))])
    judge = TestConfig('{"failed":true,"error_mode":"tool_failure","decisive_step":1,"reasoning":"bad result"}')
    [fb] = await _attribute(failure_attribution(judge), trace)
    assert fb.value == ("tool_failure" if tool_error else "other")
    assert fb.detail == IsPartialDict({"decisive_step": 1 if tool_error else None})


@pytest.mark.asyncio
async def test_missing_decisive_step_retries_the_judge() -> None:
    judge = TestConfig(
        '{"failed":true,"error_mode":"subagent_failure","reasoning":"missing figures"}',
        '{"failed":true,"error_mode":"incorrect_answer","decisive_step":0,"reasoning":"missing figures"}',
    )
    trace = _trace([ModelResponse(ModelMessage("Incomplete answer"))])

    [fb] = await _attribute(failure_attribution(judge, retries=1), trace)

    assert fb.value == "incorrect_answer"
    assert fb.detail == IsPartialDict({"failed": True, "decisive_step": 0})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "step"),
    [("cancelled", 1), ("completed", 1), (None, 1), ("failed", -1), ("failed", 3)],
)
async def test_unsubstantiated_worker_verdict_keeps_semantic_failure(status: str | None, step: int) -> None:
    call = ToolCallEvent("research")
    metadata = {"ag2.subagent.name": "worker", "ag2.subagent.status": status} if status else {}
    result = ToolResultEvent.from_call(call, ToolResult("done", metadata=metadata))
    trace = _trace([call, result, ModelResponse(ModelMessage("Incomplete answer"))])
    verdict = {"failed": True, "error_mode": "subagent_failure", "decisive_step": step, "reasoning": "missing figures"}
    judge = TestConfig(json.dumps(verdict))

    [fb] = await _attribute(failure_attribution(judge, agent_name="lead"), trace)

    assert fb.value == "other"
    assert fb.detail == IsPartialDict({"failed": True, "responsible_agent": "lead", "decisive_step": None})
    assert fb.comment == "missing figures"


@pytest.mark.asyncio()
async def test_llm_attributor_receives_subagent_outcome_and_captured_failure_text() -> None:
    judge_config = TrackingConfig(
        TestConfig(
            '{"failed": true, "error_mode": "subagent_failure", "decisive_step": 1, '
            '"reasoning": "researcher hit rate limit and fallback was unhelpful"}'
        )
    )
    scorer = failure_attribution(judge_config, key="failure", agent_name="coordinator")

    call = ToolCallEvent("custom_research", arguments='{"objective": "prices"}')
    failed = ToolResultEvent.from_call(
        call,
        ToolResult(
            "Sub-task 'researcher' failed: 429 rate limit",
            metadata={"ag2.subagent.name": "researcher", "ag2.subagent.status": "failed"},
        ),
    )
    cancel_call = ToolCallEvent("task_helper", arguments='{"objective": "extra"}')
    cancelled = ToolResultEvent.from_call(
        cancel_call,
        ToolResult(
            "Sub-task 'helper' cancelled: budget",
            metadata={"ag2.subagent.name": "helper", "ag2.subagent.status": "cancelled"},
        ),
    )
    no_text_call = ToolCallEvent("task_silent", arguments='{"objective": "audit"}')
    no_text_failed = ToolResultEvent.from_call(
        no_text_call,
        ToolResult("", metadata={"ag2.subagent.name": "silent", "ag2.subagent.status": "failed"}),
    )
    trace = _trace([
        call,
        failed,
        cancel_call,
        cancelled,
        no_text_call,
        no_text_failed,
        ModelResponse(message=ModelMessage("Could not retrieve prices.")),
    ])

    # Direct scorer calls can supply a trace without pre-projecting outputs.
    [fb] = await _attribute(scorer, trace)

    assert fb.value == "subagent_failure"
    assert fb.detail == IsPartialDict({
        "failed": True,
        "decisive_step": 1,
        "responsible_agent": "researcher",
    })
    [judge_call] = judge_config.calls
    prompt = single_text_input(judge_call)
    assert "## Final answer\nCould not retrieve prices.\n\n" in prompt.content
    assert "[1] tool result: custom_research" in prompt.content
    assert "sub-agent 'researcher' failed" in prompt.content
    assert "429 rate limit" in prompt.content
    assert "sub-agent 'helper' cancelled" in prompt.content
    assert "sub-agent 'silent' failed" in prompt.content
