# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextlib
import logging
from uuid import uuid4

import redis.asyncio as aioredis

from ag2.annotations import Context
from ag2.context import StreamId
from ag2.events import BaseEvent
from ag2.history import HistoryDecoder
from ag2.stream import MemoryStream

from .serializer import Serializer, deserialize, serialize
from .storage import RedisStorage

# Byte used to separate the origin instance ID from the serialized payload
# in Redis Pub/Sub messages.  Works for both JSON and pickle payloads.
_ORIGIN_SEP = b"\x1e"  # ASCII Record Separator


class RedisStream(MemoryStream):
    """A full-featured stream with Redis-backed pub/sub and persistent event history.

    All events flow through Redis Pub/Sub, ensuring subscribers across processes
    and machines receive every event. History is persisted to Redis.

    Event flow:
        send() → persist to Redis + dispatch locally + publish to Pub/Sub
        listener → receives from Pub/Sub → skips self-originated → dispatches

    Local subscribers see events immediately without a Redis roundtrip.
    Remote listeners receive events via Pub/Sub and dispatch to their own
    local subscribers using a captured base context for dependency injection.

    Args:
        redis_url: Redis connection URL.
        prefix: Key prefix for Redis storage and pub/sub channels.
        id: Stream ID. If None, a new UUID is generated.
        serializer: Format for events stored in and published to Redis. Defaults to
            `Serializer.JSON`.

            `Serializer.PICKLE` keeps exact Python types, but unpickling runs arbitrary
            code: anyone who can write to this Redis can execute code in every process
            that reads the stream. Use it only with a Redis you fully trust.
        decode_history: Application-owned decoder for JSON history. Return a typed
            event or ``None`` to keep a record raw and out of model replay. Without
            a decoder, JSON history cannot be used to run agent turns. Remote JSON
            Pub/Sub always delivers raw records.
    """

    def __init__(
        self,
        redis_url: str,
        *,
        prefix: str = "ag2:stream",
        id: StreamId | None = None,
        serializer: Serializer = Serializer.JSON,
        decode_history: HistoryDecoder | None = None,
    ) -> None:
        storage = RedisStorage(redis_url, prefix=prefix, serializer=serializer)
        super().__init__(storage, id=id, decode_history=decode_history if storage.returns_raw_events else None)

        # Unsubscribe the auto-registered save_event from MemoryStream.__init__
        # We handle persistence explicitly in send() to avoid double-writes
        storage_sub_id = next(iter(self._subscribers))
        self.unsubscribe(storage_sub_id)

        self._redis_storage = storage
        self._redis_url = redis_url
        self._prefix = prefix
        self._serializer = serializer
        self._channel = f"{prefix}:pubsub:{self.id}"
        self._instance_id = str(uuid4())
        self._listener_task: asyncio.Task[None] | None = None
        self._listener_ready: asyncio.Future[None] | None = None
        self._pubsub_redis = aioredis.from_url(redis_url)
        self._publish_redis = aioredis.from_url(redis_url)
        # Captured on first send() call so the listener can provide
        # proper dependency_provider context and dependencies to
        # subscribers processing events from remote instances.
        self._base_context: Context | None = None

    async def _ensure_listener(self) -> None:
        """Wait for the subscription acknowledgement or propagate a startup error."""
        listener, ready = self._listener_task, self._listener_ready
        if listener is None or ready is None or listener.done():
            ready = self._listener_ready = asyncio.get_running_loop().create_future()
            listener = self._listener_task = asyncio.create_task(self._listen(ready))
        if not ready.done():
            await asyncio.wait((listener, ready), return_when=asyncio.FIRST_COMPLETED)
            if listener.done():
                await listener
                raise ConnectionError("Redis Pub/Sub listener exited before it was ready")

    async def _listen(self, ready: asyncio.Future[None]) -> None:
        """Listen for events on the Redis Pub/Sub channel and dispatch to local subscribers."""
        async with self._pubsub_redis.pubsub() as pubsub:
            await pubsub.subscribe(self._channel)
            async for message in pubsub.listen():
                if message["type"] == "subscribe" and not ready.done():
                    # subscribe() sends the command; wait for Redis to acknowledge it.
                    ready.set_result(None)
                if message["type"] != "message":
                    continue
                try:
                    origin, payload = self._split_origin(message["data"])
                    # Events from this instance were already dispatched locally.
                    if origin == self._instance_id:
                        continue
                    event = deserialize(payload, self._serializer)
                except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
                    if self._serializer is not Serializer.JSON:
                        raise
                    logging.getLogger(__name__).warning("Ignoring invalid Redis JSON event")
                    continue
                if isinstance(event, BaseEvent):
                    ctx = self._base_context or Context(self)
                    await super().send(event, ctx)

    @staticmethod
    def _split_origin(raw: bytes) -> tuple[str | None, bytes]:
        """Split an origin-tagged message into (origin_id, payload).

        Messages are framed as ``<instance_id> <RS> <payload>``.
        If the separator is missing the entire message is treated as payload.
        """
        parts = raw.split(_ORIGIN_SEP, 1)
        if len(parts) == 2:
            return parts[0].decode(), parts[1]
        return None, raw

    async def send(self, event: BaseEvent, context: Context) -> None:
        """Persist the event, dispatch locally, and publish to Redis for remote listeners."""
        await self._ensure_listener()
        # Capture the first caller's context so the listener can reuse its
        # dependency_provider and dependencies for remotely-received events.
        if self._base_context is None:
            self._base_context = context
        # Persist once — only the sender writes to history
        await self._redis_storage.save_event(event, context)
        # Dispatch to local subscribers immediately, avoiding a Redis roundtrip
        await super().send(event, context)
        # Publish to Redis with origin tag — remote listeners dispatch,
        # local listener skips (already dispatched above).
        payload = serialize(event, self._serializer)
        tagged = self._instance_id.encode() + _ORIGIN_SEP + payload
        await self._publish_redis.publish(self._channel, tagged)

    async def close(self) -> None:
        if self._listener_task and not self._listener_task.done():
            self._listener_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._listener_task
        await self._pubsub_redis.aclose()
        await self._publish_redis.aclose()
        await self._redis_storage.close()
