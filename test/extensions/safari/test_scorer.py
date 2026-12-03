# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import threading
from typing import Any

import pytest

from ag2.eval import Feedback, Scorer, Trace
from ag2.eval.dataset import Task
from ag2.eval.scorers import Attribution
from ag2.events import ModelMessage, ModelResponse
from ag2.extensions.safari import Conversation, safari_failure_attribution


class RecordingAttributor:
    def __init__(self, step: int = 0) -> None:
        self.seen: list[Conversation] = []
        self.threads: list[int] = []
        self.step = step

    def attribute(self, conversation: Conversation) -> Attribution:
        self.seen.append(conversation)
        self.threads.append(threading.get_ident())
        return Attribution(
            failed=True,
            decisive_step=self.step,
            responsible_agent="planner",
            error_mode="arithmetic",
            reasoning="recorded evidence",
        )


async def score(scorer: Scorer, trace: Trace, references: dict[str, Any] | None = None) -> list[Feedback]:
    return await scorer(
        inputs={"input": "Add the values"},
        outputs={},
        reference_outputs=references,
        trace=trace,
        task=Task(task_id="t", inputs={}),
    )


@pytest.mark.asyncio
async def test_scorer_maps_back_to_trace_and_does_not_consume_reference_labels() -> None:
    attributor = RecordingAttributor()
    scorer = safari_failure_attribution(attributor, agent_name="planner", assume_sequential=True)
    trace = Trace(
        events=[ModelResponse(message=None), ModelResponse(message=ModelMessage("wrong"))],
        exception=None,
        duration_ms=0,
    )
    [feedback] = await score(scorer, trace, {"answer": "SECRET_REFERENCE_50"})
    assert feedback == Feedback(
        key="failure_safari",
        value="arithmetic",
        comment="recorded evidence",
        detail=Attribution(
            failed=True,
            decisive_step=1,
            responsible_agent="planner",
            error_mode="arithmetic",
            reasoning="recorded evidence",
        ).model_dump(),
    )
    assert feedback.detail is not None and feedback.detail["decisive_step"] == 1
    assert "SECRET_REFERENCE_50" not in repr(attributor.seen)
    assert attributor.threads[0] != threading.get_ident()


@pytest.mark.asyncio
async def test_empty_trace_returns_no_signal() -> None:
    attributor = RecordingAttributor()
    [feedback] = await score(safari_failure_attribution(attributor), Trace(events=[], exception=None, duration_ms=0))
    assert feedback.value is None and feedback.score is None
    assert attributor.seen == []


@pytest.mark.asyncio
async def test_missing_visibility_reports_no_blame() -> None:
    attributor = RecordingAttributor()
    trace = Trace(events=[ModelResponse(message=ModelMessage("wrong"))], exception=None, duration_ms=0)
    [feedback] = await score(safari_failure_attribution(attributor), trace)
    assert feedback.value is None
    assert "visibility" in (feedback.comment or "")
    assert attributor.seen == []


@pytest.mark.asyncio
async def test_invalid_decisive_event_is_not_silently_remapped() -> None:
    trace = Trace(events=[ModelResponse(message=ModelMessage("wrong"))], exception=None, duration_ms=0)
    [feedback] = await score(safari_failure_attribution(RecordingAttributor(5), assume_sequential=True), trace)
    assert feedback.value is None
    assert "valid decisive" in (feedback.comment or "")


def test_ambiguous_visibility_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="not both"):
        safari_failure_attribution(RecordingAttributor(), visibility=empty_visibility, assume_sequential=True)


def empty_visibility(trace: Trace) -> dict[int, tuple[int, ...]]:
    return {}
