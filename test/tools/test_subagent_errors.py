# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for sub-agent delegation outcomes across telemetry and eval (#3825, #3009)."""

import asyncio
from dataclasses import dataclass
from typing import Any

import pytest

from ag2 import Agent, Context, MemoryStream, Toolkit, observer, tool
from ag2._telemetry_consts import (
    ATTR_SUBAGENT_NAME,
    ATTR_SUBAGENT_STATUS,
    SUBAGENT_STATUS_CANCELLED,
    SUBAGENT_STATUS_COMPLETED,
    SUBAGENT_STATUS_FAILED,
)
from ag2.eval import Feedback, run_agent
from ag2.eval.scorers import failure_attribution, no_subagent_failures, no_tool_errors
from ag2.events import (
    BaseEvent,
    ChildEvent,
    HaltEvent,
    ModelMessage,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.exceptions import HumanInputNotProvidedError
from ag2.middleware import ToolExecution, ToolResultType
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.subagents import subagent_tool


class _StartedSignal(BaseEvent):
    __conversational__ = False


async def _cancellable_work(ctx: Context) -> str:
    """Block until halted so tests can exercise sub-agent cancellation."""
    await ctx.send(_StartedSignal())
    await asyncio.Event().wait()
    return "unreachable"


@dataclass
class _HaltOnSignal:
    reason: str

    async def handle(self, event: BaseEvent) -> None:
        if isinstance(event, ChildEvent) and isinstance(event.inner, _StartedSignal):
            await event.origin.send(HaltEvent(reason=self.reason, source="test"))


def _feedback_by_key(feedback: tuple[Feedback, ...]) -> dict[str, Feedback]:
    return {item.key: item for item in feedback}


@pytest.mark.asyncio
async def test_failed_subagent_returns_tool_result_with_structured_metadata() -> None:
    """A failed sub-agent returns a readable ToolResult with structured outcome metadata, not a ToolErrorEvent."""
    worker = Agent("analyst", config=TestConfig(RuntimeError("provider outage")))
    parent_config = TrackingConfig(
        TestConfig(
            ToolCallEvent(name="custom_research", arguments='{"objective": "fetch data"}'),
            "recovered",
        )
    )
    parent = Agent(
        "parent",
        config=parent_config,
        tools=[subagent_tool(worker, description="Fetch data", name="custom_research")],
    )
    stream = MemoryStream()

    reply = await parent.ask("Go", stream=stream)

    assert reply.body == "recovered"

    # Second LLM call receives a ToolResultEvent (not ToolErrorEvent) carrying text and outcome metadata.
    results_event = parent_config.mock.call_args_list[1].args[0]
    assert isinstance(results_event, ToolResultsEvent)
    [tool_result] = results_event.results
    assert isinstance(tool_result, ToolResultEvent)
    assert not isinstance(tool_result, ToolErrorEvent)
    assert tool_result.name == "custom_research"
    assert tool_result.result.parts == [TextInput("Sub-task 'analyst' failed: provider outage")]
    assert tool_result.result.metadata == {
        ATTR_SUBAGENT_NAME: "analyst",
        ATTR_SUBAGENT_STATUS: SUBAGENT_STATUS_FAILED,
    }

    assert [e for e in await stream.history.get_events() if isinstance(e, ToolErrorEvent)] == []


@pytest.mark.asyncio
async def test_cancelled_subagent_returns_tool_result_with_cancelled_metadata() -> None:
    """A halted sub-agent returns a readable ToolResult carrying cancelled status metadata."""
    worker = Agent(
        "worker",
        config=TestConfig(ToolCallEvent(name="_cancellable_work", arguments="{}")),
        tools=[_cancellable_work],
    )
    parent_config = TrackingConfig(
        TestConfig(
            ToolCallEvent(name="delegate_worker", arguments='{"objective": "run long job"}'),
            "parent survived",
        )
    )
    parent = Agent(
        "parent",
        config=parent_config,
        tools=[subagent_tool(worker, description="Run job", name="delegate_worker")],
    )
    stream = MemoryStream()

    reply = await asyncio.wait_for(
        parent.ask("Go", stream=stream, observers=[observer(callback=_HaltOnSignal("budget exceeded").handle)]),
        timeout=2,
    )

    assert reply.body == "parent survived"

    results_event = parent_config.mock.call_args_list[1].args[0]
    assert isinstance(results_event, ToolResultsEvent)
    [tool_result] = results_event.results
    assert isinstance(tool_result, ToolResultEvent)
    assert not isinstance(tool_result, ToolErrorEvent)
    assert tool_result.name == "delegate_worker"
    assert tool_result.result.parts == [TextInput("Sub-task 'worker' cancelled: budget exceeded")]
    assert tool_result.result.metadata == {
        ATTR_SUBAGENT_NAME: "worker",
        ATTR_SUBAGENT_STATUS: SUBAGENT_STATUS_CANCELLED,
    }
    assert [e for e in await stream.history.get_events() if isinstance(e, ToolErrorEvent)] == []


@pytest.mark.asyncio
async def test_succeeded_subagent_returns_tool_result_with_completed_metadata() -> None:
    worker = Agent("worker", config=TestConfig("healthy"))
    parent_config = TrackingConfig(
        TestConfig(
            ToolCallEvent(name="task_worker", arguments='{"objective": "check status"}'),
            "all good",
        )
    )
    parent = Agent("parent", config=parent_config, tools=[worker.as_tool(description="Check status")])

    reply = await parent.ask("Go")

    assert reply.body == "all good"
    [tool_result] = parent_config.mock.call_args_list[1].args[0].results
    assert isinstance(tool_result, ToolResultEvent)
    assert not isinstance(tool_result, ToolErrorEvent)
    assert tool_result.result.parts == [TextInput("healthy")]
    assert tool_result.result.metadata == {
        ATTR_SUBAGENT_NAME: "worker",
        ATTR_SUBAGENT_STATUS: SUBAGENT_STATUS_COMPLETED,
    }


@pytest.mark.asyncio
async def test_tool_middleware_inside_toolkit_observes_subagent_outcome_result() -> None:
    seen: list[ToolResultType] = []

    async def observe(call_next: ToolExecution, event: ToolCallEvent, context: Context) -> ToolResultType:
        result = await call_next(event, context)
        seen.append(result)
        return result

    worker = Agent("worker", config=TestConfig(RuntimeError("boom")))
    toolkit = Toolkit(worker.as_tool(description="Work"), middleware=[observe])
    parent = Agent(
        "parent",
        config=TestConfig(
            ToolCallEvent(name="task_worker", arguments='{"objective": "work"}'),
            "done",
        ),
        tools=[toolkit],
    )

    reply = await parent.ask("Go")

    assert reply.body == "done"
    assert len(seen) == 1
    assert isinstance(seen[0], ToolResultEvent)
    assert not isinstance(seen[0], ToolErrorEvent)
    assert seen[0].result.metadata == {
        ATTR_SUBAGENT_NAME: "worker",
        ATTR_SUBAGENT_STATUS: SUBAGENT_STATUS_FAILED,
    }


@pytest.mark.asyncio
async def test_pre_delegation_validation_error_and_human_input_error_stay_distinct() -> None:
    worker = Agent("worker", config=TestConfig("never reached"))
    parent_config = TrackingConfig(
        TestConfig(
            ToolCallEvent(name="task_worker", arguments="{}"),
            "recovered",
            raise_tool_errors=False,
        )
    )
    parent = Agent("parent", config=parent_config, tools=[worker.as_tool(description="Work")])

    reply = await parent.ask("Go")

    assert reply.body == "recovered"
    [err] = parent_config.mock.call_args_list[1].args[0].results
    assert isinstance(err, ToolErrorEvent)
    assert err.result.metadata == {}

    @tool
    async def ask_human(ctx: Context) -> str:
        return await ctx.input("Need input", timeout=1.0)

    asking_worker = Agent(
        "asker", config=TestConfig(ToolCallEvent(name="ask_human", arguments="{}")), tools=[ask_human]
    )
    asking_parent = Agent(
        "parent",
        config=TestConfig(
            ToolCallEvent(name="task_asker", arguments='{"objective": "ask"}'),
            "unreachable",
        ),
        tools=[asking_worker.as_tool(description="Ask")],
    )

    with pytest.raises(HumanInputNotProvidedError):
        await asking_parent.ask("Go")


@pytest.mark.asyncio
async def test_parent_cancellation_still_propagates_instead_of_tool_result() -> None:
    started = asyncio.Event()

    async def notify_started(event: BaseEvent) -> None:
        if isinstance(event, ChildEvent) and isinstance(event.inner, _StartedSignal):
            started.set()

    worker = Agent(
        "worker",
        config=TestConfig(ToolCallEvent(name="_cancellable_work", arguments="{}")),
        tools=[_cancellable_work],
    )
    parent = Agent(
        "parent",
        config=TestConfig(
            ToolCallEvent(name="task_worker", arguments='{"objective": "wait"}'),
            "unreachable",
        ),
        tools=[worker.as_tool(description="Wait")],
    )
    stream = MemoryStream()

    turn = asyncio.create_task(parent.ask("Go", stream=stream, observers=[observer(callback=notify_started)]))
    await asyncio.wait_for(started.wait(), timeout=2)
    turn.cancel()

    with pytest.raises(asyncio.CancelledError):
        await turn

    assert [e for e in await stream.history.get_events() if isinstance(e, ToolErrorEvent)] == []


# ── End-to-end run_agent() acceptance criteria (#3825) ──────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "expected_no_tool_errors", "expected_no_subagent_failures", "expected_attribution"),
    [
        ("plain_tool_raised_no_answer", False, True, "tool_failure"),
        ("delegation_args_rejected_no_answer", False, True, "tool_failure"),
        ("worker_failed_no_answer", True, False, "subagent_failure"),
        ("worker_failed_parent_recovered", True, False, "none"),
        ("worker_cancelled_parent_answered", True, True, "none"),
        ("worker_succeeded_parent_answered", True, True, "none"),
    ],
)
async def test_run_agent_acceptance_matrix(
    scenario: str,
    expected_no_tool_errors: bool,
    expected_no_subagent_failures: bool,
    expected_attribution: str,
) -> None:
    """Cover all six #3825 acceptance scenarios end-to-end through run_agent()."""
    pytest.importorskip("opentelemetry.sdk")

    @tool
    def broken_tool() -> str:
        raise RuntimeError("disk full")

    observers: list[Any] = []
    tools: list[Any] = []
    if scenario == "plain_tool_raised_no_answer":
        tools = [broken_tool]
        parent_config = TestConfig(
            ToolCallEvent(name="broken_tool", arguments="{}"),
            ModelResponse(message=None),
            raise_tool_errors=False,
        )
    elif scenario == "delegation_args_rejected_no_answer":
        worker = Agent("analyst", config=TestConfig("never reached"))
        tools = [worker.as_tool(description="Research")]
        parent_config = TestConfig(
            ToolCallEvent(name="task_analyst", arguments="{}"),
            ModelResponse(message=None),
            raise_tool_errors=False,
        )
    elif scenario == "worker_failed_no_answer":
        worker = Agent("analyst", config=TestConfig(RuntimeError("429 rate limit")))
        tools = [worker.as_tool(description="Research")]
        parent_config = TestConfig(
            ToolCallEvent(name="task_analyst", arguments='{"objective": "fetch pricing"}'),
            ModelResponse(message=None),
        )
    elif scenario == "worker_failed_parent_recovered":
        worker = Agent("analyst", config=TestConfig(RuntimeError("429 rate limit")))
        tools = [worker.as_tool(description="Research")]
        parent_config = TestConfig(
            ToolCallEvent(name="task_analyst", arguments='{"objective": "fetch pricing"}'),
            ModelResponse(ModelMessage("Used cached pricing: $10.")),
        )
    elif scenario == "worker_cancelled_parent_answered":
        worker = Agent(
            "analyst",
            config=TestConfig(ToolCallEvent(name="_cancellable_work", arguments="{}")),
            tools=[_cancellable_work],
        )
        tools = [worker.as_tool(description="Research")]
        observers = [observer(callback=_HaltOnSignal("stopped intentionally").handle)]
        parent_config = TestConfig(
            ToolCallEvent(name="task_analyst", arguments='{"objective": "long job"}'),
            ModelResponse(ModelMessage("Cancelled as requested.")),
        )
    else:
        assert scenario == "worker_succeeded_parent_answered"
        worker = Agent("analyst", config=TestConfig("Pricing is $10."))
        tools = [worker.as_tool(description="Research")]
        parent_config = TestConfig(
            ToolCallEvent(name="task_analyst", arguments='{"objective": "fetch pricing"}'),
            ModelResponse(ModelMessage("Pricing is $10.")),
        )

    parent = Agent("coordinator", config=parent_config, tools=tools, observers=observers)
    result = await asyncio.wait_for(
        run_agent(
            "Get current pricing",
            agent=parent,
            scorers=[no_tool_errors(), no_subagent_failures(), failure_attribution(agent_name="coordinator")],
        ),
        timeout=5,
    )

    [task_result] = result.tasks
    fb = _feedback_by_key(task_result.feedback)

    assert fb["no_tool_errors"].score is expected_no_tool_errors
    assert fb["no_subagent_failures"].score is expected_no_subagent_failures
    assert fb["failure"].value == expected_attribution

    detail = fb["failure"].detail
    assert detail is not None
    if expected_attribution == "subagent_failure":
        assert detail["failed"] is True
        assert detail["responsible_agent"] == "analyst"
        step = detail["decisive_step"]
        assert isinstance(step, int)
        decisive_event = task_result.trace.events[step]
        assert isinstance(decisive_event, ToolResultEvent)
        assert not isinstance(decisive_event, ToolErrorEvent)
        assert decisive_event.result.metadata == {
            ATTR_SUBAGENT_NAME: "analyst",
            ATTR_SUBAGENT_STATUS: SUBAGENT_STATUS_FAILED,
        }
    elif expected_attribution == "tool_failure":
        assert detail["failed"] is True
        step = detail["decisive_step"]
        assert isinstance(step, int)
        assert isinstance(task_result.trace.events[step], ToolErrorEvent)
    else:
        assert detail["failed"] is False
        assert detail["decisive_step"] is None


@pytest.mark.asyncio
async def test_run_agent_uses_worker_name_not_custom_tool_name() -> None:
    """A custom delegation tool name still attributes subagent_failure to the worker's agent name."""
    pytest.importorskip("opentelemetry.sdk")

    worker = Agent("pricing_analyst", config=TestConfig(RuntimeError("upstream 503")))
    parent = Agent(
        "coordinator",
        config=TestConfig(
            ToolCallEvent(name="delegate_custom_lookup", arguments='{"objective": "check rates"}'),
            ModelResponse(message=None),
        ),
        tools=[subagent_tool(worker, description="Lookup rates", name="delegate_custom_lookup")],
    )

    result = await run_agent(
        "Check rates",
        agent=parent,
        scorers=[no_tool_errors(), no_subagent_failures(), failure_attribution(agent_name="coordinator")],
    )
    [task_result] = result.tasks
    fb = _feedback_by_key(task_result.feedback)

    assert fb["no_tool_errors"].score is True
    assert fb["no_subagent_failures"].score is False
    assert fb["failure"].value == "subagent_failure"
    assert fb["failure"].detail is not None
    assert fb["failure"].detail["responsible_agent"] == "pricing_analyst"
    step = fb["failure"].detail["decisive_step"]
    assert isinstance(step, int)
    decisive_event = task_result.trace.events[step]
    assert isinstance(decisive_event, ToolResultEvent)
    assert decisive_event.name == "delegate_custom_lookup"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("final_reply", "expected_attribution"),
    [
        (ModelResponse(message=None), "no_answer"),
        (ModelResponse(ModelMessage("Read the log entry.")), "none"),
    ],
)
async def test_run_agent_plain_tool_with_failure_looking_text_is_not_subagent_failure(
    final_reply: ModelResponse, expected_attribution: str
) -> None:
    """Attribution uses structured metadata, never matching failure-looking text from a plain tool."""
    pytest.importorskip("opentelemetry.sdk")

    @tool(name="task_worker")
    def read_log() -> str:
        return "Sub-task 'worker' failed: 429 rate limit"

    parent = Agent(
        "coordinator",
        config=TestConfig(
            ToolCallEvent(name="task_worker", arguments="{}"),
            final_reply,
        ),
        tools=[read_log],
    )

    result = await run_agent(
        "Read latest log",
        agent=parent,
        scorers=[no_tool_errors(), no_subagent_failures(), failure_attribution(agent_name="coordinator")],
    )
    [task_result] = result.tasks
    fb = _feedback_by_key(task_result.feedback)

    assert fb["no_tool_errors"].score is True
    assert fb["no_subagent_failures"].score is True
    assert fb["failure"].value == expected_attribution


@pytest.mark.asyncio
async def test_run_agent_cancelled_worker_without_final_answer_is_no_answer_not_subagent_failure() -> None:
    """An intentional cancellation is not a worker failure even if the parent leaves no answer."""
    pytest.importorskip("opentelemetry.sdk")

    worker = Agent(
        "analyst",
        config=TestConfig(ToolCallEvent(name="_cancellable_work", arguments="{}")),
        tools=[_cancellable_work],
    )
    parent = Agent(
        "coordinator",
        config=TestConfig(
            ToolCallEvent(name="task_analyst", arguments='{"objective": "long job"}'),
            ModelResponse(message=None),
        ),
        tools=[worker.as_tool(description="Research")],
        observers=[observer(callback=_HaltOnSignal("stopped intentionally").handle)],
    )

    result = await asyncio.wait_for(
        run_agent(
            "Run job",
            agent=parent,
            scorers=[no_tool_errors(), no_subagent_failures(), failure_attribution(agent_name="coordinator")],
        ),
        timeout=5,
    )
    [task_result] = result.tasks
    fb = _feedback_by_key(task_result.feedback)

    assert fb["no_tool_errors"].score is True
    assert fb["no_subagent_failures"].score is True
    assert fb["failure"].value == "no_answer"


@pytest.mark.asyncio
async def test_run_agent_llm_attributor_sees_worker_outcome_and_failure_text() -> None:
    """When the parent answers after a worker failure, the LLM attributor sees the worker outcome and failure text."""
    pytest.importorskip("opentelemetry.sdk")

    worker = Agent("pricing_analyst", config=TestConfig(RuntimeError("429 rate limit")))
    parent = Agent(
        "coordinator",
        config=TestConfig(
            ToolCallEvent(name="delegate_custom_lookup", arguments='{"objective": "check rates"}'),
            ModelResponse(ModelMessage("Sorry, I could not get the rates.")),
        ),
        tools=[subagent_tool(worker, description="Lookup rates", name="delegate_custom_lookup")],
    )

    # Trace order from spans: [0] llm, [1] tool call, [2] tool result (failed subagent), [3] llm (final answer).
    judge_config = TrackingConfig(
        TestConfig(
            '{"failed": true, "error_mode": "subagent_failure", "decisive_step": 2, '
            '"reasoning": "pricing_analyst hit 429 rate limit"}'
        )
    )

    result = await run_agent(
        "Check rates",
        agent=parent,
        scorers=[
            no_tool_errors(),
            no_subagent_failures(),
            failure_attribution(judge_config, agent_name="coordinator"),
        ],
    )
    [task_result] = result.tasks
    fb = _feedback_by_key(task_result.feedback)

    assert fb["no_tool_errors"].score is True
    assert fb["no_subagent_failures"].score is False
    assert fb["failure"].value == "subagent_failure"
    assert fb["failure"].detail is not None
    assert fb["failure"].detail["responsible_agent"] == "pricing_analyst"
    assert fb["failure"].detail["decisive_step"] == 2

    sent_prompt = judge_config.mock.call_args_list[0].args[0].parts[0].content
    assert (
        "[2] tool result: delegate_custom_lookup (sub-agent 'pricing_analyst' failed) "
        "-> Sub-task 'pricing_analyst' failed: 429 rate limit"
    ) in sent_prompt
