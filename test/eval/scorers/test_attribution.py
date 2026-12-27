# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for failure attribution (deterministic detectors + LLM attributor)."""

from typing import Any

import pytest
from dirty_equals import IsPartialDict

from ag2.eval import Feedback, InMemoryTraceSource, Scorer, TraceRef, evaluate_traces
from ag2.eval.dataset.task import Task
from ag2.eval.scorers import failure_attribution
from ag2.eval.trace import Trace
from ag2.events import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResult,
    ToolResultEvent,
)
from ag2.testing import TestConfig, TrackingConfig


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


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["failed", "cancelled"])
async def test_judge_sees_worker_outcome_but_only_a_failure_can_be_attributed(status: str) -> None:
    judge = TrackingConfig(
        TestConfig('{"failed":true,"error_mode":"subagent_failure","decisive_step":1,"reasoning":"missing prices"}')
    )
    call = ToolCallEvent("custom")
    result = ToolResult("quota exhausted", metadata={"ag2.subagent.name": "analyst", "ag2.subagent.status": status})
    trace = _trace([call, ToolResultEvent.from_call(call, result), ModelResponse(ModelMessage("Fallback"))])

    [feedback] = await _attribute(failure_attribution(judge), trace)

    [request] = judge.calls
    [prompt] = request.input_texts
    assert f"sub-agent 'analyst' {status}" in prompt
    if status == "failed":
        assert "quota exhausted" in prompt
        assert feedback.value == "subagent_failure"
        assert feedback.detail == IsPartialDict({"responsible_agent": "analyst", "decisive_step": 1})
    else:
        assert feedback.value == "other"


@pytest.mark.asyncio
async def test_an_earlier_recovered_delegation_does_not_explain_a_later_empty_answer() -> None:
    call = ToolCallEvent("custom")
    failed = ToolResultEvent.from_call(call, ToolResult("429", metadata={"ag2.subagent.status": "failed"}))
    trace = _trace([
        ModelRequest([]),
        call,
        failed,
        ModelResponse(ModelMessage("Fallback")),
        ModelRequest([]),
        ModelResponse(None),
    ])

    [feedback] = await _attribute(failure_attribution(), trace)

    assert feedback.value == "no_answer"


@pytest.mark.asyncio()
async def test_failure_mode_distribution_via_value_counts(tmp_path) -> None:
    crash = _trace([], exception=ValueError("x"))
    clean = _trace([ModelResponse(message=ModelMessage("ok"))])
    source = InMemoryTraceSource([(TraceRef("t1", task_id="t1"), crash), (TraceRef("t2", task_id="t2"), clean)])

    result = await evaluate_traces(source, scorers=[failure_attribution(key="failure")], store_dir=tmp_path)

    assert result.value_counts("failure") == {"crash": 1, "none": 1}
