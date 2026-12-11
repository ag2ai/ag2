# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2.eval import Trace
from ag2.events import ChildEvent, ModelMessage, ModelResponse, ToolCallEvent, ToolErrorEvent, ToolResultEvent
from ag2.extensions.safari import conversation_from_trace


def test_trace_conversion_requires_visibility_instead_of_guessing_concurrency() -> None:
    trace = Trace(events=[ModelResponse(message=ModelMessage("x"))], exception=None, duration_ms=0)
    with pytest.raises(ValueError, match="visibility"):
        conversation_from_trace(trace, task="q")


def test_trace_indices_and_explicit_parallel_visibility_are_preserved() -> None:
    trace = Trace(
        events=[
            ModelResponse(message=None),
            ModelResponse(message=ModelMessage("A")),
            ModelResponse(message=ModelMessage("B")),
            ModelResponse(message=ModelMessage("C")),
        ],
        exception=None,
        duration_ms=0,
    )
    result = conversation_from_trace(trace, task="q", predecessors={1: (), 2: (), 3: (1, 2)})
    assert result is not None
    assert result.event_indices == (1, 2, 3)
    assert result.conversation.predecessors == ((), (), (0, 1))


def test_only_delegation_results_are_renamed() -> None:
    call = ToolCallEvent("task_worker", arguments="{}")
    trace = Trace(
        events=[
            call,
            ToolResultEvent.from_call(call, "wrong"),
            ToolErrorEvent.from_call(call, ValueError("invalid arguments")),
        ],
        exception=None,
        duration_ms=0,
    )
    result = conversation_from_trace(
        trace, task="q", agent_name="planner", subagents={"task_worker": "worker"}, assume_sequential=True
    )
    assert result is not None
    assert tuple(event.agent for event in result.conversation.events) == ("planner", "worker", "tool:task_worker")


def test_visibility_cannot_reference_skipped_events() -> None:
    trace = Trace(
        events=[ModelResponse(message=None), ModelResponse(message=ModelMessage("x"))], exception=None, duration_ms=0
    )
    with pytest.raises(ValueError, match="converted"):
        conversation_from_trace(trace, task="q", predecessors={1: (0,)})


def test_empty_trace_has_no_attribution_input() -> None:
    assert conversation_from_trace(Trace(events=[], exception=None, duration_ms=0), task="q") is None


def test_child_event_preserves_its_recorded_author_and_outer_trace_index() -> None:
    response = ModelResponse(message=ModelMessage("wrong"))
    child = ChildEvent(
        inner=response,
        task_id="worker-task",
        path=("worker-task",),
        agent_name="worker",
        origin_event_id="response-1",
    )
    result = conversation_from_trace(
        Trace(events=[child], exception=None, duration_ms=0), task="q", agent_name="planner", assume_sequential=True
    )
    assert result is not None
    assert result.event_indices == (0,)
    assert result.conversation.events[0].agent == "worker"
