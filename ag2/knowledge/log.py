# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
import logging
from collections import Counter
from collections.abc import Iterable

from ag2.context import StreamId
from ag2.events import BaseEvent, UnknownEvent
from ag2.events._serialization import event_record, read_event_record

from .base import KnowledgeStore
from .constants import LOG_PREFIX


def _dropped_segments(entries: Iterable[str], prefix: str) -> list[tuple[int, str]]:
    """``(n, entry)`` for each ``{prefix}{n}.jsonl`` entry, in segment order; non-integer ``n`` is ignored."""
    segments: list[tuple[int, str]] = []
    for entry in entries:
        if entry.startswith(prefix) and entry.endswith(".jsonl"):
            suffix = entry[len(prefix) : -len(".jsonl")]
            if suffix.isascii() and suffix.isdigit():
                segments.append((int(suffix), entry))
    return sorted(segments)


class EventLogWriter:
    """Persists stream events to the knowledge store as WAL entries.

    Each event is serialized as a JSON line with a type tag for
    deserialization. Uses append-segmented writes: dropped events from
    compaction go to numbered segment files, final events go to the
    main log file.
    """

    def __init__(self, store: KnowledgeStore) -> None:
        self._store = store

    async def persist(self, stream_id: StreamId, events: Iterable[BaseEvent]) -> None:
        """Write final events to /log/{stream_id}.jsonl."""
        path = f"{LOG_PREFIX}{stream_id}.jsonl"
        lines = self._serialize_events(events)
        await self._store.write(path, "\n".join(lines))

    async def _list_dropped(self, stream_id: StreamId) -> list[tuple[int, str]]:
        return _dropped_segments(await self._store.list(LOG_PREFIX), f"{stream_id}.dropped-")

    async def _last_dropped_segment(self, stream_id: StreamId) -> int:
        segments = await self._list_dropped(stream_id)
        return segments[-1][0] if segments else 0

    async def persist_dropped(self, stream_id: StreamId, events: Iterable[BaseEvent]) -> None:
        """Write compaction-dropped events to /log/{stream_id}.dropped-{n}.jsonl.

        Concurrent writers may share a segment; atomic appends preserve both batches.
        """
        # Number after the highest existing segment, not the count: once an older
        # segment is gone, the count would reuse (and overwrite) a live one.
        n = await self._last_dropped_segment(stream_id) + 1
        path = f"{LOG_PREFIX}{stream_id}.dropped-{n}.jsonl"
        lines = self._serialize_events(events)
        await self._store.append(path, "\n".join(lines) + "\n")

    async def load(self, stream_id: StreamId) -> list[UnknownEvent]:
        """Load events from WAL files: all dropped segments in order, then final.

        Returns raw records as UnknownEvent. Malformed lines are skipped.
        """
        all_events: list[UnknownEvent] = []

        for _, segment in await self._list_dropped(stream_id):
            events = await self._load_file(f"{LOG_PREFIX}{segment}")
            all_events.extend(events)

        final = await self._load_file(f"{LOG_PREFIX}{stream_id}.jsonl")
        all_events.extend(final)

        return all_events

    async def _archive_missing_raw_records(
        self,
        stream_id: StreamId,
        records: list[UnknownEvent],
        retained: Iterable[BaseEvent],
        *,
        after: int,
    ) -> None:
        """Archive opaque records neither kept nor written by the strategy on this pass."""
        pending = Counter(map(_record_key, records))
        pending.subtract(_record_key(event) for event in retained if isinstance(event, UnknownEvent))
        pending = +pending  # Ignore records added by the strategy, not from the original history.
        if not pending:
            return

        raw_labels = {event.type_name for event in records}
        for number, segment in await self._list_dropped(stream_id):
            if number <= after:
                continue
            for event in await self._load_file(f"{LOG_PREFIX}{segment}"):
                if event.type_name in raw_labels and (key := _record_key(event)) in pending:
                    pending[key] -= 1
                    if pending[key] == 0:
                        del pending[key]
            if not pending:
                return

        missing: list[UnknownEvent] = []
        for event in records:
            key = _record_key(event)
            if pending[key] > 0:
                missing.append(event)
                pending[key] -= 1
        await self.persist_dropped(stream_id, missing)

    def _serialize_events(self, events: Iterable[BaseEvent]) -> list[str]:
        lines: list[str] = []
        for event in events:
            type_name, data = event_record(event)
            lines.append(json.dumps({"type": type_name, "data": data}, default=str))
        return lines

    async def _load_file(self, path: str) -> list[UnknownEvent]:
        content = await self._store.read(path)
        if not content:
            return []

        events: list[UnknownEvent] = []
        for line in content.strip().split("\n"):
            if not line:
                continue
            try:
                record = json.loads(line)
            except (ValueError, RecursionError):
                logging.getLogger(__name__).warning("Skipping malformed JSON in event log %s", path)
                continue
            if (
                not isinstance(record, dict)
                or not isinstance(event_type := record.get("type"), str)
                or not event_type
                or not isinstance(event_data := record.get("data"), dict)
            ):
                logging.getLogger(__name__).warning("Skipping invalid event record in %s", path)
                continue

            events.append(read_event_record(event_type, event_data))

        return events


def _record_key(event: UnknownEvent) -> str:
    return json.dumps(event_record(event), sort_keys=True, default=str)
