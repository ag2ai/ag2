# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextlib
import functools
import os
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from ._mutation import KnowledgeMutationScope
from .base import ChangeCallback, ChangeSubscription, _normalize
from .polling import PollingChangeWatcher

# Prefix predicate, bound as ``(len(prefix), prefix)``. Never use ``LIKE`` for
# this: it treats ``_`` and ``%`` as wildcards and folds ASCII case, while the
# other stores compare prefixes literally and case-sensitively.
_PREFIX_MATCH = "substr(path, 1, ?) = ?"

_T = TypeVar("_T")


class SqliteKnowledgeStore:
    """SQLite-backed :class:`KnowledgeStore`.

    Stores every virtual path as a row ``(path, content, version)`` in a
    single ``entries`` table. ``version`` is a monotonic integer bumped
    on every write or append and is the key the polling change watcher
    uses to detect mutations.

    SQLite does not have native change notifications, so ``on_change``
    uses :class:`PollingChangeWatcher` at a default 500ms interval.
    Callers that need lower latency pass ``poll_interval_s`` to the
    constructor.

    All store operations run on the asyncio loop's default executor so
    the blocking sqlite3 API does not stall the event loop. A single
    connection is serialized with an ``asyncio.Lock`` — SQLite's own
    file locking handles concurrent Python processes if multiple hubs
    share a database.

    This is the same protocol surface as Memory and Disk, so every
    test that parameterizes over stores picks up Sqlite automatically.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        poll_interval_s: float = 0.5,
    ) -> None:
        self._db_path: Path = Path(path)
        self._poll_interval_s = poll_interval_s
        self._conn: sqlite3.Connection | None = None
        self._lock = asyncio.Lock()

    def _ensure_connected(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS entries (
                path TEXT PRIMARY KEY,
                content BLOB NOT NULL,
                version INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS store_metadata (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                version INTEGER NOT NULL
            )
            """
        )
        # Keep versions monotonic after deletes and across store instances. Seed
        # the counter from existing entries when opening a database created by
        # an older version of the store.
        conn.execute(
            """
            INSERT OR IGNORE INTO store_metadata (id, version)
            SELECT 1, COALESCE(MAX(version), 0) FROM entries
            """
        )
        conn.commit()
        self._conn = conn
        return conn

    def _next_version(self, conn: sqlite3.Connection) -> int:
        """Allocate a persistent version inside an active write transaction."""
        conn.execute("UPDATE store_metadata SET version = version + 1 WHERE id = 1")
        row = conn.execute("SELECT version FROM store_metadata WHERE id = 1").fetchone()
        if row is None:
            raise RuntimeError("SQLite knowledge store version counter is missing")
        return int(row[0])

    async def _run(self, func: Callable[[], _T]) -> _T:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, func)

    def _sync_read(self, normalized: str) -> str | None:
        conn = self._ensure_connected()
        cur = conn.execute("SELECT content FROM entries WHERE path = ?", (normalized,))
        row = cur.fetchone()
        if row is None:
            return None
        content: bytes = row[0]
        return content.decode("utf-8")

    def _sync_write(self, normalized: str, payload: bytes) -> None:
        conn = self._ensure_connected()
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            version = self._next_version(conn)
            conn.execute(
                "INSERT OR REPLACE INTO entries (path, content, version) VALUES (?, ?, ?)",
                (normalized, payload, version),
            )

    def _sync_list(self, prefix: str) -> list[str]:
        conn = self._ensure_connected()
        cur = conn.execute(
            f"SELECT path FROM entries WHERE {_PREFIX_MATCH}",
            (len(prefix), prefix),
        )
        children: set[str] = set()
        for (p,) in cur.fetchall():
            remainder = p[len(prefix) :]
            if "/" in remainder:
                children.add(remainder.split("/")[0] + "/")
            else:
                children.add(remainder)
        return sorted(children)

    def _sync_delete(self, normalized: str, prefix: str) -> None:
        conn = self._ensure_connected()
        conn.execute("DELETE FROM entries WHERE path = ?", (normalized,))
        conn.execute(
            f"DELETE FROM entries WHERE {_PREFIX_MATCH}",
            (len(prefix), prefix),
        )
        conn.commit()

    def _sync_exists(self, normalized: str, prefix: str) -> bool:
        conn = self._ensure_connected()
        cur = conn.execute("SELECT 1 FROM entries WHERE path = ? LIMIT 1", (normalized,))
        if cur.fetchone() is not None:
            return True
        cur = conn.execute(
            f"SELECT 1 FROM entries WHERE {_PREFIX_MATCH} LIMIT 1",
            (len(prefix), prefix),
        )
        return cur.fetchone() is not None

    def _sync_append(self, normalized: str, payload: bytes) -> int:
        conn = self._ensure_connected()
        # Reserve the writer before reading: other store instances have their own
        # asyncio locks and must not append from the same stale content snapshot.
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute("SELECT content FROM entries WHERE path = ?", (normalized,))
            row = cur.fetchone()
            existing = row[0] if row else b""
            offset = len(existing)
            combined = existing + payload
            version = self._next_version(conn)
            conn.execute(
                "INSERT OR REPLACE INTO entries (path, content, version) VALUES (?, ?, ?)",
                (normalized, combined, version),
            )
        return offset

    def _sync_read_range(self, normalized: str, start: int, end: int | None) -> str:
        conn = self._ensure_connected()
        cur = conn.execute("SELECT content FROM entries WHERE path = ?", (normalized,))
        row = cur.fetchone()
        if row is None:
            return ""
        data: bytes = row[0]
        stop = len(data) if end is None else min(end, len(data))
        if start >= stop:
            return ""
        return data[start:stop].decode("utf-8", errors="strict")

    def _sync_list_versions(self, normalized: str) -> dict[str, int]:
        conn = self._ensure_connected()
        if normalized in ("", "/"):
            cur = conn.execute("SELECT path, version FROM entries")
        else:
            child_prefix = normalized + "/"
            cur = conn.execute(
                f"SELECT path, version FROM entries WHERE path = ? OR {_PREFIX_MATCH}",
                (normalized, len(child_prefix), child_prefix),
            )
        return {row[0]: int(row[1]) for row in cur.fetchall()}

    async def read(self, path: str) -> str | None:
        normalized = _normalize(path)
        async with self._lock:
            return await self._run(functools.partial(self._sync_read, normalized))

    async def write(self, path: str, content: str) -> None:
        normalized = _normalize(path)
        payload = content.encode("utf-8")
        async with self._lock:
            await self._run(functools.partial(self._sync_write, normalized, payload))

    async def write_scoped(self, path: str, content: str, *, scope: KnowledgeMutationScope) -> None:
        """Write content at the checked SQLite-backed path."""
        await self.write(scope.check_path(path), content)

    async def list(self, path: str = "/") -> list[str]:
        prefix = _normalize(path).rstrip("/") + "/"
        async with self._lock:
            return await self._run(functools.partial(self._sync_list, prefix))

    async def delete(self, path: str) -> None:
        normalized = _normalize(path)
        prefix = normalized.rstrip("/") + "/"
        async with self._lock:
            await self._run(functools.partial(self._sync_delete, normalized, prefix))

    async def delete_scoped(self, path: str, *, scope: KnowledgeMutationScope) -> None:
        """Delete a SQLite-backed subtree after checking the scope."""
        await self.delete(scope.check_path(path, recursive=True))

    async def exists(self, path: str) -> bool:
        normalized = _normalize(path)
        prefix = normalized.rstrip("/") + "/"
        async with self._lock:
            return await self._run(functools.partial(self._sync_exists, normalized, prefix))

    async def append(self, path: str, content: str) -> int:
        normalized = _normalize(path)
        payload = content.encode("utf-8")
        async with self._lock:
            return await self._run(functools.partial(self._sync_append, normalized, payload))

    async def read_range(self, path: str, start: int, end: int | None = None) -> str:
        normalized = _normalize(path)
        async with self._lock:
            return await self._run(functools.partial(self._sync_read_range, normalized, start, end))

    async def list_versions_under(self, prefix: str) -> dict[str, int]:
        """Return ``{path: version}`` for every key under ``prefix``.

        Used by :class:`PollingChangeWatcher` to diff snapshots. The
        raw version numbers are per-write monotonic ints so any change
        under ``prefix`` bumps exactly one key's version, making the
        diff loop O(keys-under-prefix).
        """
        normalized = _normalize(prefix).rstrip("/")
        async with self._lock:
            return await self._run(functools.partial(self._sync_list_versions, normalized))

    async def on_change(self, path: str, callback: ChangeCallback) -> ChangeSubscription:
        watcher = PollingChangeWatcher(
            backend=self,
            prefix=path,
            callback=callback,
            interval_s=self._poll_interval_s,
        )
        await watcher.start()
        return watcher

    def close(self) -> None:
        """Close the SQLite connection. Idempotent."""
        if self._conn is not None:
            with contextlib.suppress(Exception):
                self._conn.close()
