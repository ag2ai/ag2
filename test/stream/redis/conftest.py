# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncGenerator, Callable
from functools import partial
from uuid import UUID, uuid4

import pytest
import pytest_asyncio

from ag2.events import BaseEvent, UnknownEvent
from ag2.streams.redis import RedisStorage, RedisStream, Serializer


def _make_stream(
    streams: list[RedisStream],
    url: str,
    serializer: Serializer,
    *,
    prefix: str | None = None,
    id: UUID | None = None,
    decode_history: Callable[[UnknownEvent], BaseEvent | None] | None = None,
) -> RedisStream:
    stream = RedisStream(
        url,
        prefix=prefix or f"ag2:test:{uuid4()}",
        id=id,
        serializer=serializer,
        decode_history=decode_history,
    )
    streams.append(stream)
    return stream


# PICKLE only reads test-created objects from the Redis owned by redis_socket.
@pytest.fixture(params=[Serializer.JSON, Serializer.PICKLE], ids=["json", "pickle"])
def serializer(request: pytest.FixtureRequest) -> Serializer:
    value = request.param
    assert isinstance(value, Serializer)
    return value


@pytest_asyncio.fixture
async def redis_stream(redis_socket: str, serializer: Serializer) -> AsyncGenerator[Callable[..., RedisStream]]:
    streams: list[RedisStream] = []
    yield partial(_make_stream, streams, f"unix://{redis_socket}", serializer)
    for stream in streams:
        await stream.close()


@pytest_asyncio.fixture
async def redis_storage(redis_socket: str, serializer: Serializer) -> AsyncGenerator[RedisStorage]:
    storage = RedisStorage(f"unix://{redis_socket}", prefix=f"ag2:test:{uuid4()}", serializer=serializer)
    yield storage
    await storage.close()


@pytest.fixture
def stream_id() -> UUID:
    return uuid4()
