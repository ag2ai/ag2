# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from ._mutation import KnowledgeMutationScope, _require_scoped_store
from .base import ChangeCallback, ChangeSubscription, KnowledgeStore, _normalize


class LockedKnowledgeStore:
    """Wraps a KnowledgeStore with a Lock for concurrent access safety.

    Reads are not locked (safe for concurrent access on all backends).
    Writes and deletes acquire the lock.
    """

    def __init__(self, store: KnowledgeStore, lock: Any) -> None:
        self._store = store
        self._lock = lock

    @asynccontextmanager
    async def _locked(self, path: str, action: str) -> AsyncGenerator[None]:
        lock_name = f"store:write:{_normalize(path)}"
        acquired = await self._lock.acquire(lock_name, ttl=30.0)
        if not acquired:
            raise RuntimeError(f"Failed to acquire {action} lock for {path}")
        try:
            yield
        finally:
            await self._lock.release(lock_name)

    async def read(self, path: str) -> str | None:
        return await self._store.read(path)

    async def write(self, path: str, content: str) -> None:
        async with self._locked(path, "write"):
            await self._store.write(path, content)

    async def write_scoped(self, path: str, content: str, *, scope: KnowledgeMutationScope) -> None:
        """Lock the path and forward the scoped write to an opted-in store."""
        store = _require_scoped_store(self._store)
        async with self._locked(path, "write"):
            await store.write_scoped(path, content, scope=scope)

    async def list(self, path: str = "/") -> list[str]:
        return await self._store.list(path)

    async def delete(self, path: str) -> None:
        async with self._locked(path, "delete"):
            await self._store.delete(path)

    async def delete_scoped(self, path: str, *, scope: KnowledgeMutationScope) -> None:
        """Lock the path and forward the scoped delete to an opted-in store."""
        store = _require_scoped_store(self._store)
        async with self._locked(path, "delete"):
            await store.delete_scoped(path, scope=scope)

    async def exists(self, path: str) -> bool:
        return await self._store.exists(path)

    async def append(self, path: str, content: str) -> int:
        async with self._locked(path, "append"):
            return await self._store.append(path, content)

    async def read_range(self, path: str, start: int, end: int | None = None) -> str:
        return await self._store.read_range(path, start, end)

    async def on_change(self, path: str, callback: ChangeCallback) -> ChangeSubscription:
        return await self._store.on_change(path, callback)
