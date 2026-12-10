# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

pytest.importorskip("redis")

from redis.asyncio import Redis

from ag2.knowledge.redis import RedisKnowledgeStore

pytestmark = [
    pytest.mark.redis,
    pytest.mark.asyncio,
]

_CONNECTIONS = 20


@pytest.mark.parametrize("initial", ["", "snow☃\n"])
async def test_independent_connections_append_without_losing_entries(redis_socket: str, initial: str) -> None:
    clients = [Redis(unix_socket_path=redis_socket) for _ in range(_CONNECTIONS)]
    try:
        await clients[0].flushdb()
        stores = [RedisKnowledgeStore(client) for client in clients]
        if initial:
            await stores[0].write("/log.jsonl", initial)
        payloads = [f"entry-{i}-雪\n" for i in range(_CONNECTIONS)]

        offsets = await asyncio.gather(*(store.append("log.jsonl", text) for store, text in zip(stores, payloads)))

        for offset, text in zip(offsets, payloads):
            assert await stores[0].read_range("/log.jsonl", offset, offset + len(text.encode("utf-8"))) == text
        content = await stores[0].read("/log.jsonl")
        assert content is not None
        assert content.startswith(initial)
        assert sorted(content[len(initial) :].splitlines(keepends=True)) == sorted(payloads)
        assert (await stores[0].list_versions_under("/"))["/log.jsonl"] == _CONNECTIONS + bool(initial)
    finally:
        for client in clients:
            await client.aclose()


async def test_independent_connections_write_without_losing_or_orphaning_entries(redis_socket: str) -> None:
    """Concurrent writes to the same path from independent connections must
    leave the content and the index consistent: the final content is exactly
    one of the writes, and the index version is the last write's version.

    Before the fix, INCR + SET + ZADD were three round trips guarded only by
    a per-instance lock, so two connections could interleave into a lost
    update (content from the older write, index version behind the counter)
    or a crash could orphan the content (readable but unlistable). Several
    rounds widen the interleaving window so the race is reliably caught."""
    clients = [Redis(unix_socket_path=redis_socket) for _ in range(_CONNECTIONS)]
    try:
        await clients[0].flushdb()
        stores = [RedisKnowledgeStore(client) for client in clients]
        for round_no in range(5):
            payloads = [f"content-{round_no}-{i}" for i in range(_CONNECTIONS)]
            await asyncio.gather(*(store.write("/shared.txt", text) for store, text in zip(stores, payloads)))

            content = await stores[0].read("/shared.txt")
            assert content in payloads
            assert await stores[0].exists("/shared.txt")
            assert await stores[0].list("/") == ["shared.txt"]
            assert (await stores[0].list_versions_under("/"))["/shared.txt"] == _CONNECTIONS * (round_no + 1)
    finally:
        for client in clients:
            await client.aclose()


async def test_append_keeps_empty_and_utf8_byte_offset_semantics(redis_socket: str) -> None:
    async with Redis(unix_socket_path=redis_socket) as client:
        await client.flushdb()
        store = RedisKnowledgeStore(client)
        assert await store.append("/log.jsonl", "") == 0
        assert await store.exists("/log.jsonl")
        assert await store.append("/log.jsonl", "雪") == 0
        assert await store.append("/log.jsonl", "snow☃") == len("雪".encode())
        assert await store.read("/log.jsonl") == "雪snow☃"
        assert (await store.list_versions_under("/"))["/log.jsonl"] == 3
        await store.delete("/log.jsonl")
        assert not await store.exists("/log.jsonl")
