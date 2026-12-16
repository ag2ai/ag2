# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for failure attribution (deterministic detectors + LLM attributor)."""

from typing import Any

import pytest
from dirty_equals import IsPartialDict

from ag2._telemetry_consts import (
    ATTR_SUBAGENT_NAME,
    ATTR_SUBAGENT_STATUS,
    SUBAGENT_STATUS_CANCELLED,
    SUBAGENT_STATUS_COMPLETED,
    SUBAGENT_STATUS_FAILED,
)
from ag2.eval import Feedback, InMemoryTraceSource, Scorer, TraceRef, evaluate_traces
from ag2.eval.dataset.task import Task
from ag2.eval.scorers import ERROR_MODES, failure_attribution
from ag2.eval.trace import Trace
from ag2.events import ModelMessage, ModelResponse, ToolCallEvent, ToolErrorEvent, ToolResult, ToolResultEvent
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
        ToolResult("ready", metadata={ATTR_SUBAGENT_NAME: "helper", ATTR_SUBAGENT_STATUS: SUBAGENT_STATUS_COMPLETED}),
    )
    call = ToolCallEvent("custom_research", arguments='{"objective": "dig"}')
    failed = ToolResultEvent.from_call(
        call,
        ToolResult(
            "Sub-task 'researcher' failed: 429 rate limit",
            metadata={ATTR_SUBAGENT_NAME: "researcher", ATTR_SUBAGENT_STATUS: SUBAGENT_STATUS_FAILED},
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
async def test_subagent_failure_recovery_and_cancellation_and_plain_text() -> None:
    call = ToolCallEvent("custom_research", arguments='{"objective": "dig"}')
    failed = ToolResultEvent.from_call(
        call,
        ToolResult(
            "Sub-task 'researcher' failed: 429 rate limit",
            metadata={ATTR_SUBAGENT_NAME: "researcher", ATTR_SUBAGENT_STATUS: SUBAGENT_STATUS_FAILED},
        ),
    )
    recovered = _trace([call, failed, ModelResponse(message=ModelMessage("Answered from cache."))])
    [recovered_fb] = await _attribute(failure_attribution(), recovered, outputs={"body": "Answered from cache."})
    assert recovered_fb.value == "none"
    assert recovered_fb.detail == IsPartialDict({"failed": False, "decisive_step": None})

    cancelled = ToolResultEvent.from_call(
        call,
        ToolResult(
            "Sub-task 'researcher' cancelled: stopped",
            metadata={ATTR_SUBAGENT_NAME: "researcher", ATTR_SUBAGENT_STATUS: SUBAGENT_STATUS_CANCELLED},
        ),
    )
    [cancelled_no_ans] = await _attribute(failure_attribution(), _trace([call, cancelled, ModelResponse(message=None)]))
    assert cancelled_no_ans.value == "no_answer"

    fake_call = ToolCallEvent("task_researcher", arguments="{}")
    fake_res = ToolResultEvent.from_call(fake_call, "Sub-task 'researcher' failed: 429 rate limit")
    [fake_fb] = await _attribute(failure_attribution(), _trace([fake_call, fake_res, ModelResponse(message=None)]))
    assert fake_fb.value == "no_answer"


@pytest.mark.asyncio()
async def test_subagent_failure_without_worker_name_falls_back_cleanly() -> None:
    call = ToolCallEvent("custom_research", arguments="{}")
    failed = ToolResultEvent.from_call(
        call,
        ToolResult("", metadata={ATTR_SUBAGENT_NAME: "", ATTR_SUBAGENT_STATUS: SUBAGENT_STATUS_FAILED}),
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
        ToolResult("failed", metadata={ATTR_SUBAGENT_NAME: "worker", ATTR_SUBAGENT_STATUS: SUBAGENT_STATUS_FAILED}),
    )
    tool_call = ToolCallEvent("plain", arguments="{}")
    tool_err = ToolErrorEvent.from_call(tool_call, RuntimeError("boom"))

    [sub_first] = await _attribute(failure_attribution(), _trace([sub_call, sub_fail, tool_call, tool_err]))
    assert sub_first.value == "subagent_failure"
    assert sub_first.detail == IsPartialDict({"decisive_step": 1, "responsible_agent": "worker"})

    [tool_first] = await _attribute(failure_attribution(), _trace([tool_call, tool_err, sub_call, sub_fail]))
    assert tool_first.value == "tool_failure"
    assert tool_first.detail == IsPartialDict({"decisive_step": 1})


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
            metadata={ATTR_SUBAGENT_NAME: "researcher", ATTR_SUBAGENT_STATUS: SUBAGENT_STATUS_FAILED},
        ),
    )
    cancel_call = ToolCallEvent("task_helper", arguments='{"objective": "extra"}')
    cancelled = ToolResultEvent.from_call(
        cancel_call,
        ToolResult(
            "Sub-task 'helper' cancelled: budget",
            metadata={ATTR_SUBAGENT_NAME: "helper", ATTR_SUBAGENT_STATUS: SUBAGENT_STATUS_CANCELLED},
        ),
    )
    no_text_call = ToolCallEvent("task_silent", arguments='{"objective": "audit"}')
    no_text_failed = ToolResultEvent.from_call(
        no_text_call,
        ToolResult("", metadata={ATTR_SUBAGENT_NAME: "silent", ATTR_SUBAGENT_STATUS: SUBAGENT_STATUS_FAILED}),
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

    [fb] = await _attribute(scorer, trace, outputs={"body": "Could not retrieve prices."})

    assert fb.value == "subagent_failure"
    assert fb.detail == IsPartialDict({
        "failed": True,
        "decisive_step": 1,
        "responsible_agent": "researcher",
    })
    sent_prompt = judge_config.mock.call_args_list[0].args[0].parts[0].content
    assert (
        "[1] tool result: custom_research (sub-agent 'researcher' failed) -> Sub-task 'researcher' failed: 429 rate limit"
        in sent_prompt
    )
    assert (
        "[3] tool result: task_helper (sub-agent 'helper' cancelled) -> Sub-task 'helper' cancelled: budget"
        in sent_prompt
    )
    assert "[5] tool result: task_silent (sub-agent 'silent' failed)\n" in sent_prompt
