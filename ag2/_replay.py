# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Replay invariants for a trimmed span of history.

Every reducer of history — the assembly policies, the limiter middleware, and the
compaction strategies — cuts the event list at an index and replays
``events[cut:]`` to the provider. That tail has to stand on its own, and four
retained events cannot:

| retained event             | required companion             | if missing                      |
|----------------------------|--------------------------------|---------------------------------|
| tool result                | the **call** it answers        | orphan ``function_call_output`` |
| builtin (server-side) call | its **reasoning** item         | orphan ``web_search_call``      |
| local call event           | the **response** announcing it | maps to nothing at all          |
| response with tool calls   | its **provider turn item**     | tool calls vanish, silently     |

The remedy differs by caller because what they own differs: a policy or limiter
persists nothing, so it drops the offending event (:func:`replayable_span`);
compaction persists everything it drops, so it moves the cut (:func:`snap`) —
filtering there would leave an event neither retained nor persisted.

A hosted OpenAI ``shell_call`` needs the ``shell_call_output`` *after* it, which a
prefix cut cannot remove — only an unfinished turn can, so that one is enforced in
``ag2.config.openai.mappers`` instead.
"""

from collections.abc import Sequence

from ag2.events import (
    BaseEvent,
    BuiltinToolCallEvent,
    ClientToolCallEvent,
    DrainedModelRequest,
    ModelRequest,
    ModelResponse,
    ProviderReplay,
    ToolCallEvent,
    ToolCallsEvent,
    ToolResultEvent,
    ToolResultsEvent,
    is_conversational,
    is_nested_tool_event,
)


def _answerable_ids(events: Sequence[BaseEvent]) -> set[str]:
    """Ids of calls a span can answer — local calls and builtin ones alike.

    A builtin call arrives as its own event and never appears in
    ``ModelResponse.tool_calls``, so a check that reads only the response misses
    it and concludes its result is orphaned no matter what is retained.
    """
    ids: set[str] = set()
    for event in events:
        if isinstance(event, ModelResponse) and is_conversational(event) and event.tool_calls:
            ids.update(call.id for call in event.tool_calls.calls)
        elif isinstance(event, BuiltinToolCallEvent) and not is_nested_tool_event(event):
            ids.add(event.id)
    return ids


def _required_ids(event: BaseEvent) -> set[str]:
    """Call ids this event is a result for; empty for everything else."""
    if isinstance(event, ToolResultsEvent):
        return {result.parent_id for result in event.results if result.parent_id}
    if isinstance(event, ToolResultEvent) and event.parent_id:
        return {event.parent_id}
    return set()


def _is_anchor(event: BaseEvent) -> bool:
    """True for an item the builtin calls of its response are paired with.

    ``ProviderReplay`` marks the requirement and the event's own
    ``__replay_role__`` names which half of it applies, so neither durability nor
    the event's base classes decide this. Durability answers a different question
    (storage, not replay), and reading the role off ``ModelReasoning`` would
    misfile any provider whose turn carrier happened to subclass it.
    """
    return isinstance(event, ProviderReplay) and event.__replay_role__ == "anchor"


def _is_turn_item(event: BaseEvent) -> bool:
    """True for provider-native state standing in for a whole assistant turn.

    The other ``ProviderReplay`` role: some providers hand back an object that is
    the only way to reconstruct the turn they just produced. ``XAIAssistantEvent``
    carries the response proto, and xai-sdk offers no way to build an assistant
    message with ``tool_calls`` from primitives. Anchors are excluded — they cover
    a single builtin call, which is a narrower relationship than a whole turn.
    """
    return isinstance(event, ProviderReplay) and event.__replay_role__ == "turn"


def _prune(events: Sequence[BaseEvent], cut: int) -> list[BaseEvent]:
    """``events[cut:]`` with every event the cut orphaned removed.

    ``anchor`` is the nearest preceding durable reasoning item, tracked across the
    whole list rather than read off the events adjacent to the cut. That makes the
    answer independent of whatever else the provider interleaved into the response,
    and silent for models that emit no reasoning at all — a builtin call that
    never had an anchor cannot lose one.

    It is scoped to one response, though: a reasoning item anchors only the builtin
    calls of the response that emitted it, and conversational ``ModelRequest`` /
    ``ModelResponse`` close that response. Service input views do not. Without
    the reset a stale anchor from an earlier response
    would condemn a later builtin call that never needed one — and a history can
    genuinely mix the two, since the same model emits a reasoning item only when
    asked for a summary (see ``ag2.config.openai.openai_responses_client``).
    """
    anchor: int | None = None
    turn_item: int | None = None
    kept: list[BaseEvent] = []
    for index, event in enumerate(events):
        orphaned_turn = False
        if _is_anchor(event):
            anchor = index
        elif _is_turn_item(event):
            turn_item = index
        elif isinstance(event, ModelRequest) and is_conversational(event):
            anchor = None
            turn_item = None
        elif isinstance(event, ModelResponse) and is_conversational(event):
            anchor = None
            # The response consumes the turn item emitted just before it. Only
            # tool calls are lost without it — the text is on the response
            # itself — so a plain answer survives the item being cut away.
            orphaned_turn = turn_item is not None and turn_item < cut and bool(event.tool_calls.calls)
            turn_item = None
        if index < cut:
            continue
        if isinstance(event, BuiltinToolCallEvent) and anchor is not None and anchor < cut:
            continue
        if orphaned_turn:
            continue
        kept.append(event)

    answerable = _answerable_ids(kept)
    return [
        event
        for event in kept
        if is_nested_tool_event(event) or (_required_ids(event) <= answerable and _announced_ids(event) <= answerable)
    ]


def _announced_ids(event: BaseEvent) -> set[str]:
    """Call ids this event merely announces, carrying no replayable content.

    A provider replays calls from the ``ModelResponse`` that requested them.
    Standalone call events, batch wrappers, and dispatch events for client tools
    announce those same calls to subscribers. Without the response they map to
    no input item at all, so a span reduced to them is as unsendable as an empty
    one. Builtin calls are excluded: they carry their own provider item.
    """
    if isinstance(event, ToolCallsEvent):
        return {call.id for call in event.calls}
    if isinstance(event, (ToolCallEvent, ClientToolCallEvent)) and not isinstance(event, BuiltinToolCallEvent):
        return {event.id}
    return set()


def is_tool_round_boundary(event: BaseEvent) -> bool:
    """Whether the event moves on from the current batch of tool results."""
    return (
        isinstance(event, (ModelRequest, ModelResponse))
        and not isinstance(event, DrainedModelRequest)
        and is_conversational(event)
    )


def _split_tool_round_start(events: Sequence[BaseEvent]) -> int | None:
    """Find the active round when its results arrived in separate batches.

    A mixed client handoff records local results first and client results on
    resume. Keep those batches together; a single batch keeps the usual window
    behavior, including a window that keeps only drained input.
    """
    result_batches: list[set[str]] = []
    for i in range(len(events) - 1, -1, -1):
        event = events[i]
        if isinstance(event, ToolResultsEvent) and is_conversational(event):
            result_batches.append(_required_ids(event))
        elif is_tool_round_boundary(event):
            if not isinstance(event, ModelResponse):
                return None
            call_ids = {call.id for call in event.tool_calls.calls}
            if sum(not call_ids.isdisjoint(batch) for batch in result_batches) < 2:
                return None
            # Retain any provider turn items and builtin anchors before the response.
            for previous in range(i - 1, -1, -1):
                boundary = events[previous]
                if isinstance(boundary, (ModelRequest, ModelResponse)) and is_conversational(boundary):
                    return previous + 1
            return 0
    return None


def replayable_span(
    events: Sequence[BaseEvent], cut: int, *, allow_empty: bool = False, keep_split_tool_round: bool = False
) -> list[BaseEvent]:
    """Return ``events[cut:]`` reduced to what a provider will accept on its own.

    Drop orphans rather than widening to retain them. Event-count reducers can
    opt in to keeping a split tool round; token budgets keep their original cut.
    If pruning leaves no conversation, widen to avoid an empty request unless
    the caller already retains a separate conversational prefix.
    """
    if keep_split_tool_round and (active_start := _split_tool_round_start(events)) is not None:
        cut = min(cut, active_start)
    kept = _prune(events, cut)
    while not allow_empty and not any(map(is_conversational, kept)) and cut > 0:
        cut -= 1
        kept = _prune(events, cut)
    return kept


def is_replayable(events: Sequence[BaseEvent], cut: int) -> bool:
    """True when ``events[cut:]`` needs nothing the cut dropped."""
    return len(_prune(events, cut)) == len(events) - cut


def snap(events: Sequence[BaseEvent], cut: int) -> int:
    """Advance ``cut`` to the next index whose retained span is replayable.

    Advancing only ever drops more events, so a caller's budget still holds
    afterwards, and the events skipped over are the caller's to persist. Treat a
    tail with only non-conversational events as empty: it cannot stand in for the
    last round, so compaction falls back to retaining history. A cut of 0 trims
    nothing and is returned untouched.
    """
    if cut <= 0:
        return 0
    while cut < len(events) and not is_replayable(events, cut):
        cut += 1
    return cut if any(map(is_conversational, events[cut:])) else len(events)
