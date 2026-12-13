# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterable
from typing import cast

import redis.asyncio as aioredis

from ag2.annotations import Context
from ag2.context import StreamId
from ag2.events import BaseEvent
from ag2.history import Storage

from .serializer import Serializer, deserialize, serialize


class RedisStorage(Storage):
    """Redis-backed storage implementing the Storage protocol from ag2.history.

    Args:
        redis_url: Redis connection URL.
        prefix: Key prefix for stored event lists.
        serializer: Format for events stored in Redis. Defaults to `Serializer.JSON`.

            `Serializer.PICKLE` keeps exact Python types, but unpickling runs arbitrary
            code: anyone who can write to this Redis can execute code in every process
            that reads the history. Use it only with a Redis you fully trust.
    """

    def __init__(
        self,
        redis_url: str,
        prefix: str = "ag2:stream",
        serializer: Serializer = Serializer.JSON,
    ) -> None:
        self._redis = aioredis.from_url(redis_url)
        self._prefix = prefix
        self._serializer = serializer

    @property
    def returns_raw_events(self) -> bool:
        """Whether history reads return opaque records rather than concrete events."""
        return self._serializer is Serializer.JSON

    def _key(self, stream_id: StreamId) -> str:
        return f"{self._prefix}:{stream_id}"

    async def save_event(self, event: BaseEvent, context: Context) -> None:
        stream_id = context.stream.id
        await self._redis.rpush(self._key(stream_id), serialize(event, self._serializer))

    async def get_history(self, stream_id: StreamId) -> Iterable[BaseEvent]:
        # Entries are bytes unless the URL turns on `decode_responses`, which pickle/JSON payloads do not support.
        raw = cast("list[bytes]", await self._redis.lrange(self._key(stream_id), 0, -1))
        return [deserialize(item, self._serializer) for item in raw]

    async def set_history(self, stream_id: StreamId, events: Iterable[BaseEvent]) -> None:
        key = self._key(stream_id)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.delete(key)
            for event in events:
                pipe.rpush(key, serialize(event, self._serializer))
            await pipe.execute()

    async def drop_history(self, stream_id: StreamId) -> None:
        await self._redis.delete(self._key(stream_id))

    async def close(self) -> None:
        await self._redis.aclose()
