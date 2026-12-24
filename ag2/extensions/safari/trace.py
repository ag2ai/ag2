# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Text-only AG2 trace conversion with explicit visibility and event-index mapping."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ag2.eval import Trace
from ag2.events import (
    BaseEvent,
    ChildEvent,
    ModelResponse,
    TaskCompleted,
    TaskFailed,
    TextInput,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResultEvent,
)

from .types import Conversation, Event

__all__ = ("TraceConversation", "conversation_from_trace")


@dataclass(frozen=True, slots=True)
class TraceConversation:
    """Converted inputs and the original trace index of every candidate event."""

    conversation: Conversation
    event_indices: tuple[int, ...]


def conversation_from_trace(
    trace: Trace,
    *,
    task: str,
    agent_name: str = "assistant",
    subagents: Mapping[str, str] | None = None,
    predecessors: Mapping[int, Sequence[int]] | None = None,
    assume_sequential: bool = False,
) -> TraceConversation | None:
    """Convert recorded text events using their visibility and author mappings.

    ``predecessors`` maps each converted **trace event index** to its visible
    converted predecessor indices. Supply it for parallel/partial histories.
    Set ``assume_sequential=True`` for sequential, fully visible executions.

    Model responses and calls belong to ``agent_name`` (or a ChildEvent's
    public author). Tool results belong to ``tool:<name>`` unless ``subagents``
    identifies a delegation result. Tool errors retain their tool identity.
    """
    if predecessors is not None and assume_sequential:
        raise ValueError("choose explicit visibility or assume_sequential, not both")
    events, indices = [], []
    for index, event in enumerate(trace.events):
        speaker = event.agent_name if isinstance(event, ChildEvent) else agent_name
        converted = _event(event.source_event, speaker, subagents or {})
        if converted is not None:
            events.append(converted)
            indices.append(index)
    if not events:
        return None
    if predecessors is None:
        if not assume_sequential:
            raise ValueError(
                "trace order does not establish visibility; supply predecessors or explicitly assume_sequential"
            )
        conversation = Conversation.sequential(task, events)
    else:
        lookup = {source: i for i, source in enumerate(indices)}
        if set(predecessors) != set(indices) or any(
            p not in lookup for values in predecessors.values() for p in values
        ):
            raise ValueError("visibility must cover exactly the converted trace-event indices")
        parents = tuple(tuple(lookup[p] for p in predecessors[source]) for source in indices)
        conversation = Conversation(task, tuple(events), parents)
    return TraceConversation(conversation, tuple(indices))


def _event(event: BaseEvent, speaker: str, subagents: Mapping[str, str]) -> Event | None:
    if isinstance(event, ToolErrorEvent):
        return Event(f"tool:{event.name}", f"error: {event.error}")
    if isinstance(event, ToolResultEvent):
        if any(not isinstance(part, TextInput) for part in event.result.parts):
            raise ValueError(
                "SAFARI trace conversion requires text tool results; provide a faithful text conversation explicitly"
            )
        content = "\n".join(part.content for part in event.result.parts if isinstance(part, TextInput))
        agent = subagents.get(event.name, f"tool:{event.name}") if event.name is not None else "tool:unknown"
        return Event(agent, content) if content.strip() else None
    if isinstance(event, ToolCallEvent):
        return Event(speaker, f"calls {event.name}({event.arguments})")
    if isinstance(event, ModelResponse):
        return Event(speaker, event.content) if event.content and event.content.strip() else None
    if isinstance(event, TaskFailed):
        return Event(event.agent_name, f"failed: {event.error}")
    if isinstance(event, TaskCompleted) and event.result is not None and str(event.result).strip():
        return Event(event.agent_name, str(event.result))
    return None
