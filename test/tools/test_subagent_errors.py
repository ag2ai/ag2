# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Delegation outcomes as seen by the parent model and by evaluation (#3825, #3009)."""

from importlib.util import find_spec

import pytest
from dirty_equals import IsPartialDict

from ag2 import Agent, observer, tool
from ag2.eval import run_agent
from ag2.eval.scorers import failure_attribution, no_subagent_failures, no_tool_errors
from ag2.events import (
    HaltEvent,
    ModelResponse,
    TaskStarted,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResult,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.subagents import subagent_tool


@observer(TaskStarted)
async def stop_worker(event: TaskStarted) -> None:
    await event.origin.send(HaltEvent(reason="budget exceeded", source="test"))


def research() -> ToolCallEvent:
    return ToolCallEvent("custom_research", arguments='{"objective":"fetch pricing"}')


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "text"),
    [
        ("failed", "Sub-task 'worker' failed: provider outage"),
        ("cancelled", "Sub-task 'worker' cancelled: budget exceeded"),
        ("completed", "healthy"),
    ],
)
async def test_worker_outcome_is_a_readable_result(status: str, text: str) -> None:
    worker = Agent("worker", config=TestConfig(RuntimeError("provider outage") if status == "failed" else "healthy"))
    delegate = subagent_tool(worker, description="Fetch data", name="custom_research")
    call = research()
    config = TrackingConfig(TestConfig(call, "done"))
    parent = Agent("parent", config=config, tools=[delegate])

    await parent.ask("Go", observers=[stop_worker] if status == "cancelled" else [])

    _, second = config.calls
    results = second.messages[-1]
    assert isinstance(results, ToolResultsEvent)
    expected = ToolResult(text, metadata={"ag2.subagent.name": "worker", "ag2.subagent.status": status})
    assert results.results == [ToolResultEvent.from_call(call, expected)]


@tool
def broken_tool() -> str:
    raise RuntimeError("429 rate limit")


@tool(name="task_worker")
def read_log() -> str:
    return "Sub-task 'worker' failed: 429 rate limit"


@pytest.mark.asyncio
@pytest.mark.skipif(
    find_spec("opentelemetry") is None or find_spec("opentelemetry.sdk") is None, reason="run_agent needs ag2[tracing]"
)
@pytest.mark.parametrize(
    ("call", "status", "answer", "tools_ok", "workers_ok", "mode"),
    [
        (ToolCallEvent("broken_tool"), None, None, False, True, "tool_failure"),
        (ToolCallEvent("custom_research"), None, None, False, True, "tool_failure"),
        (research(), "failed", None, True, False, "subagent_failure"),
        (research(), "failed", "Used cache", True, False, "none"),
        (research(), "cancelled", "Stopped as requested", True, True, "none"),
        (research(), "completed", "Pricing is $10", True, True, "none"),
        (research(), "cancelled", None, True, True, "no_answer"),
        (ToolCallEvent("task_worker"), None, None, True, True, "no_answer"),
    ],
)
async def test_run_agent_delegation_outcomes(
    call: ToolCallEvent, status: str | None, answer: str | None, tools_ok: bool, workers_ok: bool, mode: str
) -> None:
    worker = Agent("analyst", config=TestConfig(RuntimeError("429") if status == "failed" else "Pricing is $10"))
    parent = Agent(
        "coordinator",
        config=TestConfig(call, answer or ModelResponse(None), raise_tool_errors=tools_ok),
        tools=[broken_tool, read_log, worker.as_tool(description="Research", name="custom_research")],
        observers=[stop_worker] if status == "cancelled" else [],
    )
    run = await run_agent(
        "Get current pricing",
        agent=parent,
        scorers=[no_tool_errors(), no_subagent_failures(), failure_attribution(agent_name="coordinator")],
    )

    [task] = run.tasks
    tools, workers, failure = task.feedback
    assert (tools.score, workers.score, failure.value) == (tools_ok, workers_ok, mode)
    [event] = task.trace.events_of(ToolResultEvent)
    assert type(event) is (ToolResultEvent if tools_ok else ToolErrorEvent)
    expected = {"ag2.subagent.name": "analyst", "ag2.subagent.status": status} if status else {}
    assert event.result.metadata == expected
    assert failure.detail == IsPartialDict({
        "responsible_agent": "analyst" if mode == "subagent_failure" else "coordinator",
        "decisive_step": task.trace.events.index(event) if mode in ("tool_failure", "subagent_failure") else None,
    })
