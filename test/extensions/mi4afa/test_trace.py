# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterable
from uuid import uuid4

import pytest

from ag2 import Agent, Context
from ag2.eval import Trace, run_agent
from ag2.events import (
    BaseEvent,
    DataInput,
    HumanMessage,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TaskCompleted,
    TaskFailed,
    TaskStarted,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolNotFoundEvent,
    ToolResultEvent,
    ToolResultsEvent,
    Usage,
    UsageEvent,
)
from ag2.exceptions import ToolNotFoundError
from ag2.extensions.mi4afa import Conversation, TraceConversation, Turn, conversation_from_trace, subagent_names
from ag2.middleware import approval_required
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import ToolResult, Toolkit
from ag2.tools.subagents import background_agent_tool, subagent_tool
from test._helpers import ScriptedHuman, lookup
from test.extensions._helpers import assert_tool_round, requires_tracing


def _trace(events: Iterable[BaseEvent]) -> Trace:
    return Trace(events=events, exception=None, duration_ms=0)


class TestTraceConversation:
    def test_turns_and_event_indices(self) -> None:
        search = ToolCallEvent("search", arguments='{"q": "ticket price"}')
        flaky = ToolCallEvent("flaky")
        events = [
            TaskStarted(task_id="t1", agent_name="researcher", objective="find prices"),
            ModelResponse(ModelMessage("I will search.")),
            search,
            ToolResultEvent.from_call(search, "daily ticket: $60"),
            flaky,
            ToolErrorEvent.from_call(flaky, RuntimeError("timeout")),
            UsageEvent(usage=Usage(prompt_tokens=1)),
            TaskCompleted(task_id="t1", agent_name="researcher", objective="find", result="$60", task_stream=uuid4()),
            TaskFailed(task_id="t2", agent_name="coder", objective="sum", error=ValueError("bad sum")),
            ModelResponse(message=None),
            ModelResponse(ModelMessage("The answer is $65.")),
        ]
        expected = (
            Turn("planner", "I will search."),
            Turn("planner", 'calls search({"q": "ticket price"})'),
            Turn("tool:search", "daily ticket: $60"),
            Turn("planner", "calls flaky({})"),
            Turn("tool:flaky", "error: timeout"),
            Turn("researcher", "$60"),
            Turn("coder", "failed: bad sum"),
            Turn("planner", "The answer is $65."),
        )
        assert conversation_from_trace(_trace(events), question="Q", ground_truth="$55", agent_name="planner") == (
            TraceConversation(Conversation("Q", "$55", expected), (1, 2, 3, 4, 5, 7, 8, 10))
        )

    def test_delegation_maps_only_results_not_errors_or_other_tools(self) -> None:
        delegate = ToolCallEvent("task_researcher", arguments='{"objective": "find prices"}')
        retry = ToolCallEvent("task_researcher", arguments='{"objective": "find prices again"}')
        search = ToolCallEvent("search")
        events = [
            delegate,
            ToolResultEvent.from_call(delegate, "$60"),
            retry,
            ToolErrorEvent.from_call(retry, RuntimeError("timeout")),
            search,
            ToolResultEvent.from_call(search, "no results"),
        ]
        converted = conversation_from_trace(
            _trace(events),
            question="Q",
            ground_truth="A",
            agent_name="planner",
            subagents={"task_researcher": "researcher"},
        )
        expected = (
            Turn("planner", 'calls task_researcher({"objective": "find prices"})'),
            Turn("researcher", "$60"),
            Turn("planner", 'calls task_researcher({"objective": "find prices again"})'),
            Turn("tool:task_researcher", "error: timeout"),
            Turn("planner", "calls search({})"),
            Turn("tool:search", "no results"),
        )
        assert converted == TraceConversation(Conversation("Q", "A", expected), (0, 1, 2, 3, 4, 5))

    def test_default_speaker_multipart_results_and_empty_task(self) -> None:
        data = DataInput({"price": 60})
        trace = _trace([
            ModelResponse(ModelMessage("hi")),
            ToolResultEvent.from_call(ToolCallEvent("prices"), ToolResult("found", data)),
            TaskCompleted(task_id="t", agent_name="worker", objective="report", task_stream=uuid4()),
        ])
        expected = (Turn("assistant", "hi"), Turn("tool:prices", f"found\n{data!r}"), Turn("worker", ""))
        assert conversation_from_trace(trace, question="Q", ground_truth="A") == TraceConversation(
            Conversation("Q", "A", expected), (0, 1, 2)
        )

    @pytest.mark.parametrize("events", [(), (ModelResponse(message=None),), (ModelResponse(ModelMessage("")),)])
    def test_without_turns(self, events: tuple[BaseEvent, ...]) -> None:
        assert conversation_from_trace(_trace(events), question="Q", ground_truth="A") is None


def test_subagent_names_reads_only_unambiguous_delegations() -> None:
    coder = Agent("coder")
    researcher = Agent("researcher")
    writer = Agent("writer")
    reviewer = Agent("reviewer")
    auditor = Agent("auditor")
    planner = Agent(
        "planner",
        tools=[
            coder.as_tool(description="Write code."),
            subagent_tool(researcher, description="Research.", name="ask_research"),
            Toolkit(writer.as_tool(description="Write.")),
            reviewer.as_tool(description="Review.", middleware=[approval_required()]),
            Toolkit(auditor.as_tool(description="Audit."), middleware=[approval_required()]),
            background_agent_tool(coder, description="Code in the background."),
            lookup,
        ],
    )
    assert subagent_names(planner) == {"task_coder": "coder", "ask_research": "researcher", "task_writer": "writer", "background_task_coder": "coder"}
    assert subagent_names(coder) == {}


async def _delegation_trace(
    context: Context,
    worker: TrackingConfig,
    replies: TestConfig | TrackingConfig,
    *,
    human: ScriptedHuman | None = None,
) -> tuple[Trace, dict[str, str]]:
    calculator = Agent("Calculator", config=worker)
    delegate = calculator.as_tool(
        description="Do arithmetic.", stream=context.stream, middleware=[approval_required()] if human else []
    )
    planner = Agent("Planner", tools=[delegate], hitl_hook=human)
    result = await run_agent("What is 2 + 2?", agent=planner, model_config=replies)
    [task] = result.tasks
    assert task.trace.exception is None
    return task.trace, subagent_names(planner)


async def _run_delegation(
    context: Context, worker: TrackingConfig, call: ToolCallEvent, *, human: ScriptedHuman | None = None
) -> tuple[Trace, dict[str, str], ToolResultEvent]:
    replies = TrackingConfig(TestConfig(call, "The answer is 5.", raise_tool_errors=False))
    trace, names = await _delegation_trace(context, worker, replies, human=human)
    first, second = replies.calls
    request = ModelRequest([TextInput("What is 2 + 2?")])
    assert first.messages == (request,)
    calls = ToolCallsEvent([call])
    assert second.messages[:4] == (request, ModelResponse(tool_calls=calls), calls, call)
    assert second.messages[4:-2] == ((HumanMessage("n"),) if human else ())
    message, results = second.messages[-2:]
    assert isinstance(message, ToolResultEvent)
    assert (message.parent_id, message.name) == (call.id, call.name)
    assert results == ToolResultsEvent([message])
    assert not message.result.final
    return trace, names, message


def _expected(call: ToolCallEvent, reply: Turn, *, final_index: int = 3) -> TraceConversation:
    history = (Turn("Planner", f"calls task_Calculator({call.arguments})"), reply, Turn("Planner", "The answer is 5."))
    return TraceConversation(Conversation("Q", "4", history), (1, 2, final_index))


@pytest.mark.asyncio
async def test_parent_trace_skips_forwarded_worker_tool_calls(context: Context) -> None:
    query = ToolCallEvent("lookup")
    worker = TrackingConfig(TestConfig(query, "Found 42."))
    researcher = Agent("researcher", config=worker, tools=[lookup])
    delegate = ToolCallEvent("task_researcher", arguments='{"objective": "find price"}')
    planner = Agent(
        "planner",
        config=TestConfig(delegate, "The price is $42."),
        tools=[researcher.as_tool(description="Find a price.")],
    )

    await planner.ask("Price?", stream=context.stream)

    first, followup = worker.calls
    assert first.messages == (ModelRequest([TextInput("find price")]),)
    assert_tool_round(first, followup, query, "42")
    parent = _trace(await context.stream.history.get_events())
    [completed] = parent.events_of(TaskCompleted)
    assert completed.task_stream != context.stream.id
    child = _trace(await context.stream.history.storage.get_history(completed.task_stream))
    assert child.events_of(ToolCallEvent) == (query,)
    [result] = child.events_of(ToolResultEvent)
    assert type(result) is ToolResultEvent and not result.result.final
    assert result == ToolResultEvent.from_call(query, "42")

    # A live trace includes both task completion and the delegation tool's result.
    turns = (
        Turn("planner", 'calls task_researcher({"objective": "find price"})'),
        Turn("researcher", "Found 42."),
        Turn("tool:task_researcher", "Found 42."),
        Turn("planner", "The price is $42."),
    )
    assert conversation_from_trace(parent, question="Price?", ground_truth="$42", agent_name="planner") == (
        TraceConversation(Conversation("Price?", "$42", turns), (3, 12, 13, 15))
    )


@requires_tracing()
@pytest.mark.asyncio
class TestEvalDelegation:
    @pytest.mark.parametrize("fail", [False, True], ids=["completed", "failed"])
    async def test_result_belongs_to_subagent(self, context: Context, fail: bool) -> None:
        missing = ToolCallEvent("missing_tool")
        worker = TrackingConfig(TestConfig(missing if fail else "2 + 2 = 5"))
        call = ToolCallEvent("task_Calculator", arguments='{"objective": "add 2 and 2"}')
        trace, names, message = await _run_delegation(context, worker, call)

        first, *follow_up = worker.calls
        assert first.messages == (ModelRequest([TextInput("add 2 and 2")]),)
        history = list(await context.stream.history.get_events())
        if fail:
            assert isinstance(history[-1], TaskFailed)
            [retry] = follow_up
            error = retry.messages[-2]
            assert type(error) is ToolNotFoundEvent
            assert type(error.error) is ToolNotFoundError
            # TrackingConfig deep-copies exceptions; compare the actual model-facing result and call linkage.
            expected = ToolNotFoundEvent.from_call(missing, ToolNotFoundError(missing.name))
            assert (error.parent_id, error.name, error.result) == (missing.id, missing.name, expected.result)
            assert not error.result.final
            content = "Sub-task 'Calculator' failed: Tool `missing_tool` not found"
        else:
            assert isinstance(history[-1], TaskCompleted)
            assert not follow_up
            content = "2 + 2 = 5"
        status = "failed" if fail else "completed"
        expected_result = ToolResult(
            content, metadata={"ag2.subagent.name": "Calculator", "ag2.subagent.status": status}
        )
        assert type(message) is ToolResultEvent
        assert message == ToolResultEvent.from_call(call, expected_result)
        assert names == {"task_Calculator": "Calculator"}
        unnamed = conversation_from_trace(trace, question="Q", ground_truth="4", agent_name="Planner")
        named = conversation_from_trace(trace, question="Q", ground_truth="4", agent_name="Planner", subagents=names)
        assert unnamed == _expected(call, Turn("tool:task_Calculator", content))
        assert named == _expected(call, Turn("Calculator", content))

    async def test_missing_objective_never_reaches_the_worker(self, context: Context) -> None:
        worker = TrackingConfig(TestConfig("2 + 2 = 5"))
        call = ToolCallEvent("task_Calculator")
        # A missing field retains the entire input, including the live context, in the
        # validation error. Read it from the trace instead of deep-copying it in TrackingConfig.
        replies = TestConfig(call, "The answer is 5.", raise_tool_errors=False)
        trace, names = await _delegation_trace(context, worker, replies)

        assert worker.calls == []
        assert await context.stream.history.get_events() == []
        [rejection] = trace.events_of(ToolErrorEvent)
        assert "objective" in str(rejection.error)
        assert "Field required" in str(rejection.error)
        converted = conversation_from_trace(
            trace, question="Q", ground_truth="4", agent_name="Planner", subagents=names
        )
        assert converted == _expected(call, Turn("tool:task_Calculator", f"error: {rejection.error}"))

    async def test_invalid_arguments_never_reach_the_worker(self, context: Context) -> None:
        worker = TrackingConfig(TestConfig("2 + 2 = 5"))
        call = ToolCallEvent("task_Calculator", arguments='{"objective": null}')
        trace, names, message = await _run_delegation(context, worker, call)

        assert worker.calls == []
        assert await context.stream.history.get_events() == []
        assert type(message) is ToolErrorEvent
        assert "objective" in str(message.error)
        assert "valid string" in str(message.error)
        converted = conversation_from_trace(
            trace, question="Q", ground_truth="4", agent_name="Planner", subagents=names
        )
        assert converted == _expected(call, Turn("tool:task_Calculator", f"error: {message.error}"))

    async def test_denial_belongs_to_tool_not_worker(self, context: Context) -> None:
        worker = TrackingConfig(TestConfig("2 + 2 = 5"))
        call = ToolCallEvent("task_Calculator", arguments='{"objective": "add 2 and 2"}')
        human = ScriptedHuman("n")
        trace, names, message = await _run_delegation(context, worker, call, human=human)

        assert human.questions == 1
        assert worker.calls == []
        assert await context.stream.history.get_events() == []
        assert names == {}
        assert type(message) is ToolResultEvent
        denial = "User denied the tool call request"
        assert message == ToolResultEvent.from_call(call, denial)
        converted = conversation_from_trace(
            trace, question="Q", ground_truth="4", agent_name="Planner", subagents=names
        )
        assert converted == _expected(call, Turn("tool:task_Calculator", denial), final_index=5)
