# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Async eval integration; inference runs off the event-loop thread."""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

from ag2.eval import Feedback, Scorer, Trace
from ag2.eval.scorers import Attribution

from .trace import conversation_from_trace
from .types import Conversation

__all__ = ("safari_failure_attribution",)


class _Attributor(Protocol):
    def attribute(self, conversation: Conversation) -> Attribution: ...


def safari_failure_attribution(
    attributor: _Attributor,
    *,
    key: str = "failure_safari",
    agent_name: str = "assistant",
    subagents: Mapping[str, str] | None = None,
    visibility: Callable[[Trace], Mapping[int, Sequence[int]]] | None = None,
    assume_sequential: bool = False,
) -> Scorer:
    """Name the decisive event, agent and category of known-failed runs.

    ``visibility`` provides a public predecessor mapping for each trace, in
    original trace-event indices. ``assume_sequential=True`` declares that
    every event sees all preceding events.
    Feedback.value is the category; Feedback.detail contains the standard
    Attribution with decisive_step mapped back into trace.events.
    """
    if visibility is not None and assume_sequential:
        raise ValueError("choose explicit visibility or assume_sequential, not both")
    return Scorer(
        _SAFARIScorer(attributor, key, agent_name, dict(subagents or {}), visibility, assume_sequential), key=key
    )


class _SAFARIScorer:
    def __init__(
        self,
        attributor: _Attributor,
        key: str,
        agent: str,
        subagents: Mapping[str, str],
        visibility: Callable[[Trace], Mapping[int, Sequence[int]]] | None,
        sequential: bool,
    ) -> None:
        self.attributor = attributor
        self.key = key
        self.agent = agent
        self.subagents = subagents
        self.visibility = visibility
        self.sequential = sequential

    async def __call__(self, inputs: dict[str, Any], trace: Trace) -> Feedback:
        task = inputs.get("input")
        if task is None:
            raise ValueError("SAFARI needs the observed task in inputs['input']")
        converted = conversation_from_trace(
            trace,
            task=str(task),
            agent_name=self.agent,
            subagents=self.subagents,
            predecessors=self.visibility(trace) if self.visibility is not None else None,
            assume_sequential=self.sequential,
        )
        if converted is None:
            return Feedback(key=self.key, comment="trace has no text events to attribute")
        attribution = await asyncio.to_thread(self.attributor.attribute, converted.conversation)
        step = attribution.decisive_step
        if step is None or not 0 <= step < len(converted.event_indices):
            raise ValueError("the attributor returned no valid decisive event")
        attribution = attribution.model_copy(update={"decisive_step": converted.event_indices[step]})
        return Feedback(
            key=self.key, value=attribution.error_mode, comment=attribution.reasoning, detail=attribution.model_dump()
        )
