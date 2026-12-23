# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import logging
from collections.abc import Callable
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from ag2._replay import is_tool_round_boundary
from ag2.annotations import Context
from ag2.events import (
    AggregationCheckpoint,
    AggregationCompleted,
    AggregationFailed,
    AggregationStarted,
    BaseEvent,
    ClientToolHandoff,
    CompactionCompleted,
    CompactionFailed,
    CompactionStarted,
    ModelRequest,
    ModelResponse,
    ToolCallsEvent,
    ToolResultsEvent,
    UnknownEvent,
    UsageEvent,
    estimated_tokens,
    is_conversational,
)
from ag2.events._serialization import event_record
from ag2.middleware.base import BaseMiddleware
from ag2.usage import collect_usage_events, usage_event_from
from ag2.utils import AGENT_CONTEXT_DEPENDENCY_KEY

from .base import KnowledgeStore
from .log import EventLogWriter

if TYPE_CHECKING:
    from ag2.aggregate import AggregateStrategy, AggregateTrigger
    from ag2.compact import CompactStrategy, CompactTrigger


class _CompactionMiddleware(BaseMiddleware):
    """Triggers compaction after agent turns when thresholds are exceeded."""

    def __init__(
        self,
        event: BaseEvent,
        context: Context,
        *,
        actor_name: str,
        strategy: "CompactStrategy",
        store: KnowledgeStore | None,
        trigger: "CompactTrigger",
    ) -> None:
        super().__init__(event, context)
        self._actor_name = actor_name
        self._strategy = strategy
        self._store = store
        self._trigger = trigger
        self._last_compact_event_count = 0

    async def on_turn(
        self,
        call_next: Callable[..., Any],
        event: BaseEvent,
        context: Context,
    ) -> Any:
        result = await call_next(event, context)

        # Keep the original calls and local results until the client can resume the batch.
        if isinstance(result, ClientToolHandoff):
            return result

        events = list(await context.stream.history.get_events())
        # Count only conversational events — transient artifacts and persisted
        # telemetry (UsageEvent) must not drive compaction, even if persist_all.
        conversation_events = [e for e in events if is_conversational(e)]
        event_count = len(conversation_events)

        # Prevent double compaction — skip if count hasn't grown since last
        if event_count <= self._last_compact_event_count:
            return result

        should_compact = False
        if self._trigger.max_events > 0 and event_count > self._trigger.max_events:
            should_compact = True
        if self._trigger.max_tokens > 0:
            # Sized over every event: telemetry weighs nothing, but retained
            # status is resent on each call and must count toward the budget.
            estimated = sum(estimated_tokens(e, self._trigger.chars_per_token) for e in events)
            if estimated > self._trigger.max_tokens:
                should_compact = True

        if should_compact:
            strategy_name = type(self._strategy).__name__
            await context.send(
                CompactionStarted(
                    agent=self._actor_name,
                    strategy=strategy_name,
                    event_count=len(events),
                )
            )
            # Collected live rather than re-read from history afterwards: the
            # summarization call's own record is sent *while* the strategy runs,
            # so it is in neither ``events`` nor what the strategy returns. A
            # subscriber sees it as it is sent, which needs no assumption about
            # how history grew in the meantime and no second full read of it.
            spent_during: list[UsageEvent] = []
            try:
                with context.stream.where(UsageEvent).sub_scope(collect_usage_events(spent_during)):
                    compacted = await self._compact_and_archive(events, context)
            except Exception as exc:
                logging.getLogger(__name__).exception("Compaction failed for %s", self._actor_name)
                with suppress(Exception):
                    await context.send(
                        CompactionFailed(
                            agent=self._actor_name,
                            strategy=strategy_name,
                            error_type=type(exc).__name__,
                            error=str(exc),
                        )
                    )
                return result

            await context.stream.history.replace(
                _with_usage_events(before=events, compacted=compacted, spent_during=spent_during)
            )
            self._last_compact_event_count = len([e for e in compacted if is_conversational(e)])

            usage = getattr(self._strategy, "last_usage", {})
            await context.send(
                CompactionCompleted(
                    agent=self._actor_name,
                    strategy=strategy_name,
                    events_before=len(events),
                    events_after=len(compacted),
                    llm_calls=1 if usage else 0,
                    usage=usage,
                )
            )

        return result

    async def _compact_and_archive(self, events: list[BaseEvent], context: Context) -> list[BaseEvent]:
        raw = [event for event in events if isinstance(event, UnknownEvent)]
        if self._store is None or not raw:
            return await self._strategy.compact(events, context, self._store)

        writer = EventLogWriter(self._store)
        stream_id = context.stream.id
        last_segment = await writer._last_dropped_segment(stream_id)
        compacted = await self._strategy.compact(events, context, self._store)
        await writer._archive_missing_raw_records(stream_id, raw, compacted, after=last_segment)
        return compacted


def _with_usage_events(
    *,
    before: list[BaseEvent],
    compacted: list[BaseEvent],
    spent_during: list[UsageEvent],
) -> list[BaseEvent]:
    """``compacted``, with every token record of the run put back around it.

    Compaction replaces stream history with what its strategy retained, and
    ``UsageEvent`` is the only thing ``UsageReport`` reads (`ADR 0014`), so
    without this a run that compacted under-reports what it cost — on
    ``AgentReply.usage()`` and on every transport that reports spend. Two
    records are lost, for two different reasons: those outside the retained
    window, which the strategy drops along with the conversation, and the
    summarization call's own, which is emitted *while* the strategy runs and is
    therefore absent from the snapshot the strategy returns. ``spent_during``
    carries the second kind, collected from the stream as they were sent.

    The records are rebuilt from ``before`` rather than from ``compacted``, so a
    strategy that retained a record and one that dropped it read the same: each
    record of the run appears exactly once, whatever the strategy did with it.
    The one case this does not cover is a strategy that *synthesises* a new
    ``UsageEvent`` into its returned list without sending it — that record is
    dropped here because it was never published as a source accounting record.
    A strategy that ``context.send``s its spend, as the built-in ones do, is
    accounted correctly. Source ``event_id`` values survive serialization, so
    retained or replayed representations of a publication count once.

    Order is telemetry from before the compaction, then the retained
    conversation, then what was spent during it. That is not the chronological
    order of the run — records from inside the retained window are hoisted ahead
    of the conversation they were interleaved with — but the token records keep
    their order relative to each other, which is what consumers that group by
    first appearance need (AG-UI's per-``(provider, model)`` list among them).

    None of this feeds the model or moves the compaction trigger: ``UsageEvent``
    is not conversational (`ADR 0010`).

    Note that the kept records accumulate: every compaction carries forward
    every record the stream has seen, so a long-lived stream keeps one event per
    model call for its whole life and each compaction rewrites all of them. That
    is the cost of `ADR 0014`'s decision to keep spend in the event log; bounding
    it belongs with that decision, not here.
    """
    return [
        *(e for e in before if usage_event_from(e) is not None),
        *(e for e in compacted if usage_event_from(e) is None),
        *spent_during,
    ]


class _CompactionMiddlewareFactory:
    """Factory for _CompactionMiddleware."""

    def __init__(
        self,
        strategy: "CompactStrategy",
        trigger: "CompactTrigger",
    ) -> None:
        self._strategy = strategy
        self._trigger = trigger

    def __call__(self, event: BaseEvent, context: Context) -> _CompactionMiddleware:
        return _CompactionMiddleware(
            event,
            context,
            actor_name=context.dependencies[AGENT_CONTEXT_DEPENDENCY_KEY].name,
            strategy=self._strategy,
            store=_effective_store(context),
            trigger=self._trigger,
        )


def _starts_turn(event: BaseEvent) -> bool:
    return isinstance(event, ModelRequest) and event.starts_turn and is_conversational(event)


def _work_event_count(history: list[BaseEvent]) -> int:
    countable = (ModelRequest, ModelResponse, ToolCallsEvent, ToolResultsEvent)
    return sum(1 for event in history if isinstance(event, countable) and is_conversational(event))


def _deferred_aggregation(history: list[BaseEvent], trigger: BaseEvent) -> AggregationCheckpoint | None:
    if not isinstance(trigger, ToolResultsEvent) or not is_conversational(trigger):
        return None

    # Only the incoming results can resume a checkpoint in the current round.
    unanswered = {result.parent_id for result in trigger.results}
    for event in reversed(history):
        if isinstance(event, AggregationCheckpoint):
            if not unanswered.isdisjoint(event.pending_call_ids):
                return event
        elif is_tool_round_boundary(event):
            break
        elif isinstance(event, ToolResultsEvent) and is_conversational(event):
            unanswered.difference_update(result.parent_id for result in event.results)
    return None


async def _advance_deferred_aggregation(
    context: Context, checkpoint: AggregationCheckpoint, work_event_count: int
) -> None:
    # Update the record before the client result so it survives a retry from
    # that result. Preserve the raw archives of every other history record.
    history = list(await context.stream.history._get_archive_events())
    previous_record = event_record(checkpoint)
    for index in range(len(history) - 1, -1, -1):
        event = history[index]
        if isinstance(event, (AggregationCheckpoint, UnknownEvent)) and event_record(event) == previous_record:
            history[index] = AggregationCheckpoint(
                pending_call_ids=checkpoint.pending_call_ids,
                work_events_before=work_event_count,
                created_at=checkpoint.created_at,
            )
            await context.stream.history.replace(history)
            return


class _AggregationMiddleware(BaseMiddleware):
    """Triggers aggregation after agent turns when thresholds are exceeded.

    Counts and deferred baselines live in stream history. Each ``ask()`` and
    ``resume()`` builds a fresh middleware instance.

    ``every_n_turns`` counts the requests that open logical turns, not inbox
    drains within those turns. ``every_n_events`` fires when the work event
    count crosses a multiple of the threshold during the current turn,
    which handles non-uniform growth (e.g. tool-heavy turns). ``on_end``
    fires unconditionally once the turn completes. A client handoff suspends
    the turn; thresholds crossed before the handoff are processed when it completes.
    """

    def __init__(
        self,
        event: BaseEvent,
        context: Context,
        *,
        actor_name: str,
        strategy: "AggregateStrategy",
        store: KnowledgeStore,
        trigger: "AggregateTrigger",
    ) -> None:
        super().__init__(event, context)
        self._actor_name = actor_name
        self._strategy = strategy
        self._store = store
        self._trigger = trigger

    async def on_turn(
        self,
        call_next: Callable[..., Any],
        event: BaseEvent,
        context: Context,
    ) -> Any:
        threshold = self._trigger.every_n_events
        checkpoint = None
        work_event_baseline = 0
        if threshold > 0:
            history = list(await context.stream.history.get_events())
            checkpoint = _deferred_aggregation(history, event)
            work_event_baseline = _work_event_count(history) if checkpoint is None else checkpoint.work_events_before

        result: Any = None
        try:
            result = await call_next(event, context)
        finally:
            if isinstance(result, ClientToolHandoff):
                if threshold > 0:
                    # Save the actual baseline, not the logical turn start: a retry
                    # may already have aggregated part of that turn on failure.
                    await context.stream.history.append(
                        AggregationCheckpoint(
                            pending_call_ids=[call.id for call in result.tool_calls.calls],
                            work_events_before=work_event_baseline,
                        ),
                        context,
                    )
            else:
                await self._aggregate_if_due(context, work_event_baseline, checkpoint)

        return result

    async def _aggregate_if_due(
        self, context: Context, work_event_baseline: int, checkpoint: AggregationCheckpoint | None
    ) -> None:
        events = [e for e in await context.stream.history.get_events() if not isinstance(e, AggregationCheckpoint)]
        should_aggregate = self._trigger.on_end

        if self._trigger.every_n_turns > 0:
            turn_count = sum(1 for e in events if _starts_turn(e))
            if turn_count > 0 and turn_count % self._trigger.every_n_turns == 0:
                should_aggregate = True

        threshold = self._trigger.every_n_events
        if threshold > 0:
            work_events_after = _work_event_count(events)
            if work_events_after // threshold > work_event_baseline // threshold:
                should_aggregate = True
                if checkpoint is not None:
                    await _advance_deferred_aggregation(context, checkpoint, work_events_after)

        if not should_aggregate:
            return

        strategy_name = type(self._strategy).__name__
        with suppress(Exception):
            await context.send(
                AggregationStarted(
                    agent=self._actor_name,
                    strategy=strategy_name,
                    event_count=len(events),
                )
            )
        try:
            await self._strategy.aggregate(events, context, self._store)
            usage = getattr(self._strategy, "last_usage", {})
            await context.send(
                AggregationCompleted(
                    agent=self._actor_name,
                    strategy=strategy_name,
                    event_count=len(events),
                    llm_calls=1 if usage else 0,
                    usage=usage,
                )
            )
        except Exception as exc:
            logging.getLogger(__name__).exception("Aggregation failed for %s", self._actor_name)
            with suppress(Exception):
                await context.send(
                    AggregationFailed(
                        agent=self._actor_name,
                        strategy=strategy_name,
                        error_type=type(exc).__name__,
                        error=str(exc),
                    )
                )


class _AggregationMiddlewareFactory:
    """Factory for _AggregationMiddleware."""

    def __init__(
        self,
        strategy: "AggregateStrategy",
        trigger: "AggregateTrigger",
    ) -> None:
        self._strategy = strategy
        self._trigger = trigger

    def __call__(self, event: BaseEvent, context: Context) -> _AggregationMiddleware:
        return _AggregationMiddleware(
            event,
            context,
            actor_name=context.dependencies[AGENT_CONTEXT_DEPENDENCY_KEY].name,
            strategy=self._strategy,
            store=_effective_store(context),
            trigger=self._trigger,
        )


def _effective_store(context: Context) -> KnowledgeStore:
    """The invocation's effective ``KnowledgeStore`` dependency."""
    store: KnowledgeStore = context.dependencies[KnowledgeStore]
    return store
