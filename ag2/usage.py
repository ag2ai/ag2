# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Account once for each source UsageEvent, including descendant costs.

The event log is the source of truth. Delegation preserves the original record,
including its identity, kind, provider and model; it generates no usage rollup.
"""

from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace

from .events import BaseEvent, Usage, UsageEvent

__all__ = (
    "UsageRecord",
    "UsageReport",
    "collect_usage_events",
    "usage_event_from",
)


class _UsageCollector:
    def __init__(self, into: list[UsageEvent]) -> None:
        self.into = into

    async def __call__(self, event: BaseEvent) -> None:
        record = usage_event_from(event)
        if record is not None:
            self.into.append(record)


def collect_usage_events(into: list[UsageEvent]) -> Callable[[BaseEvent], Awaitable[None]]:
    """Collect source accounting records from a UsageEvent subscription."""
    return _UsageCollector(into)


@dataclass(frozen=True, slots=True)
class UsageRecord:
    """Usage attributed to a single stage of a run."""

    usage: Usage
    kind: str
    """The original source stage, preserved across delegation boundaries."""
    model: str | None = None
    provider: str | None = None
    finish_reason: str | None = None
    label: str | None = None
    """Optional source label; archived subtask records use an agent name."""


def _sum_usage(events: Sequence[UsageEvent]) -> Usage:
    """Sum source records without presenting a partial breakdown as complete."""
    if len(events) == 1:
        return events[0].usage
    total = sum((event.usage for event in events), Usage())
    # Most providers omit counters they don't use. Some protocols explicitly
    # distinguish an unknown count from a measured zero. Keep that distinction
    # within each group, without changing ordinary Usage arithmetic.
    unknown = {
        f.name: None
        for event in events
        if event.missing_counts_unknown
        for f in fields(Usage)
        if getattr(event.usage, f.name) is None
    }
    return replace(total, **unknown) if unknown else total


@dataclass(frozen=True, slots=True)
class UsageReport:
    """Aggregated token usage for a run, broken down by stage."""

    total: Usage = field(default_factory=Usage)
    records: tuple[UsageRecord, ...] = ()
    by_model: Mapping[str, Usage] = field(default_factory=dict)
    by_provider: Mapping[str, Usage] = field(default_factory=dict)
    by_kind: Mapping[str, Usage] = field(default_factory=dict)

    @classmethod
    def from_events(cls, events: Iterable[BaseEvent]) -> "UsageReport":
        sources: list[UsageEvent] = []
        by_model: dict[str, list[UsageEvent]] = defaultdict(list)
        by_provider: dict[str, list[UsageEvent]] = defaultdict(list)
        by_kind: dict[str, list[UsageEvent]] = defaultdict(list)
        seen: set[str] = set()
        for event in events:
            usage_event = usage_event_from(event)
            if usage_event is None or usage_event.event_id in seen:
                continue
            seen.add(usage_event.event_id)
            # A measured zero is still a report when absence means unknown.
            if not usage_event.usage and not (
                usage_event.missing_counts_unknown and usage_event.usage.total_tokens == 0
            ):
                continue
            sources.append(usage_event)
            if usage_event.model is not None:
                by_model[usage_event.model].append(usage_event)
            if usage_event.provider is not None:
                by_provider[usage_event.provider].append(usage_event)
            by_kind[usage_event.kind].append(usage_event)

        return cls(
            total=_sum_usage(sources),
            records=tuple(_record_for(source) for source in sources),
            by_model={key: _sum_usage(group) for key, group in by_model.items()},
            by_provider={key: _sum_usage(group) for key, group in by_provider.items()},
            by_kind={key: _sum_usage(group) for key, group in by_kind.items()},
        )


def _record_for(event: UsageEvent) -> UsageRecord:
    return UsageRecord(
        usage=event.usage,
        kind=event.kind,
        model=event.model,
        provider=event.provider,
        finish_reason=event.finish_reason,
        label=event.label,
    )


def usage_event_from(event: BaseEvent) -> UsageEvent | None:
    """Read a source accounting record, also accepting archived observation envelopes."""
    event = event.source_event
    return event if isinstance(event, UsageEvent) else None
