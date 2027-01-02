# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
from collections.abc import AsyncIterator
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
import respx

from ag2.events import ModelRequest, TextInput
from ag2.extensions.supabase import SupabaseKnowledgeStore
from ag2.knowledge import EventLogWriter, KnowledgeMutationScope, KnowledgeStore, ScopedKnowledgeStore

URL = "https://example.supabase.co"
RPC = URL + "/rest/v1/rpc/ag2_knowledge_"


@pytest.mark.asyncio
class TestSupabaseKnowledgeStore:
    @respx.mock
    async def test_credentials_and_literal_paths(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SUPABASE_URL", URL)
        monkeypatch.setenv("SUPABASE_KEY", "sb_publishable_test")
        route = respx.post(RPC + "put").respond(json=3)
        store = SupabaseKnowledgeStore(access_token="user-token", namespace="project")
        try:
            assert isinstance(store, KnowledgeStore)
            assert isinstance(store, ScopedKnowledgeStore)
            assert await store.append("a//../b/", "é") == 3
            request = route.calls.last.request
            assert request.headers["apikey"] == "sb_publishable_test"
            assert request.headers["authorization"] == "Bearer user-token"
            assert json.loads(request.content) == {
                "p_path": "/a/../b",
                "p_namespace": "project",
                "p_data": "w6k=",
                "p_append": True,
            }
        finally:
            await store.close()

    @respx.mock
    @pytest.mark.parametrize("status, error", [(401, PermissionError), (403, PermissionError), (500, RuntimeError)])
    async def test_api_errors(self, status: int, error: type[Exception]) -> None:
        route = respx.post(RPC + "read").respond(status, text="secret payload")
        store = SupabaseKnowledgeStore(URL, "sb_secret_test")
        try:
            with pytest.raises(error) as exc:
                await store.read("/missing")
            assert "secret" not in str(exc.value)
            assert "authorization" not in route.calls.last.request.headers
        finally:
            await store.close()

    @respx.mock
    @pytest.mark.parametrize(
        "failure, error", [(httpx.ReadTimeout, TimeoutError), (httpx.ConnectError, ConnectionError)]
    )
    async def test_no_blind_append_retry(self, failure: type[httpx.HTTPError], error: type[Exception]) -> None:
        route = respx.post(RPC + "put").mock(side_effect=failure("private"))
        store = SupabaseKnowledgeStore(URL, "secret")
        try:
            with pytest.raises(error) as exc:
                await store.append("/log", "record")
            assert "private" not in str(exc.value)
            assert route.call_count == 1
        finally:
            await store.close()

    async def test_scope_and_close(self) -> None:
        store = SupabaseKnowledgeStore(URL, "key")
        scope = KnowledgeMutationScope("/log")
        with pytest.raises(PermissionError):
            await store.write_scoped("//LOG/events", "oops", scope=scope)
        with pytest.raises(PermissionError):
            await store.delete_scoped("/", scope=scope)
        with pytest.raises(ValueError):
            await store.read("bad\x00path")
        await store.close()
        await store.close()
        with pytest.raises(RuntimeError, match="closed"):
            await store.exists("/")

    @respx.mock
    async def test_empty_content_missing_record_and_byte_ranges(self) -> None:
        route = respx.post(RPC + "read").mock(
            side_effect=[
                httpx.Response(200, content="null"),
                httpx.Response(200, json=""),
                httpx.Response(200, json="8J+MjA=="),
            ]
        )
        store = SupabaseKnowledgeStore(URL, "key")
        try:
            assert await store.read("missing") is None
            assert await store.read("empty") == ""
            assert await store.read_range("notes", 3, 7) == "🌌"
            assert json.loads(route.calls.last.request.content) == {
                "p_namespace": "default",
                "p_path": "/notes",
                "p_start": 3,
                "p_end": 7,
            }
        finally:
            await store.close()

    @respx.mock
    async def test_close_stops_polling(self) -> None:
        versions = respx.post(RPC + "versions").respond(json=[])
        store = SupabaseKnowledgeStore(URL, "key", poll_interval_s=0.05)
        changes: asyncio.Queue[str] = asyncio.Queue()
        subscription = await store.on_change("/", changes.put)
        await store.close()
        await asyncio.sleep(0.1)
        assert versions.call_count == 1
        await subscription.close()


@pytest.mark.parametrize("key", ["", "bad\nheader", "é"])
def test_invalid_key_does_not_fall_back_to_server_credentials(key: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUPABASE_KEY", "server-key")
    with pytest.raises(ValueError):
        SupabaseKnowledgeStore(URL, key)


@pytest.mark.parametrize("url", ["http://remote.example", "https://key@example.org", "https://example.org/?token=a"])
def test_reject_insecure_or_credentialed_url(url: str) -> None:
    with pytest.raises(ValueError, match="project URL"):
        SupabaseKnowledgeStore(url, "key")


@pytest_asyncio.fixture
async def stores() -> AsyncIterator[tuple[SupabaseKnowledgeStore, SupabaseKnowledgeStore, SupabaseKnowledgeStore]]:
    url, key = os.getenv("SUPABASE_TEST_URL"), os.getenv("SUPABASE_TEST_KEY")
    if not url or not key:
        pytest.skip("Set SUPABASE_TEST_URL and SUPABASE_TEST_KEY for an isolated schema.sql installation")
    namespace = f"ag2-test-{uuid4()}"
    first = SupabaseKnowledgeStore(url, key, namespace=namespace, poll_interval_s=0.05)
    second = SupabaseKnowledgeStore(url, key, namespace=namespace)
    other = SupabaseKnowledgeStore(url, key, namespace=namespace + "-other")
    try:
        yield first, second, other
    finally:
        try:
            await asyncio.gather(first.delete("/"), other.delete("/"))
        finally:
            await asyncio.gather(first.close(), second.close(), other.close())


@pytest.mark.asyncio
class TestSupabaseIntegration:
    async def test_authenticated_owners(self) -> None:
        url = os.getenv("SUPABASE_TEST_URL")
        key = os.getenv("SUPABASE_TEST_KEY")
        a, b = os.getenv("SUPABASE_TEST_TOKEN_A"), os.getenv("SUPABASE_TEST_TOKEN_B")
        if not url or not key or not a or not b:
            pytest.skip("Provide two distinct signed-in users for Supabase RLS tests")
        namespace = f"ag2-test-{uuid4()}"
        first = SupabaseKnowledgeStore(url, key, namespace=namespace, access_token=a)
        second = SupabaseKnowledgeStore(url, key, namespace=namespace, access_token=b)
        try:
            await first.write("entry", "private")
            assert await second.read("entry") is None
            assert await second.list() == []
            assert not await second.exists("entry")
            assert await second.append("entry", "other") == 0
            await second.delete("/")
            assert await first.read("entry") == "private"
        finally:
            try:
                await asyncio.gather(first.delete("/"), second.delete("/"))
            finally:
                await asyncio.gather(first.close(), second.close())

    async def test_paths_and_namespaces(self, stores: tuple[SupabaseKnowledgeStore, ...]) -> None:
        store, second, other = stores
        path = "/a%_'中文"
        assert await store.read(path) is None
        assert await store.read_range(path, 0) == ""
        await store.write(path, "")
        assert await store.read(path) == ""
        await store.write(path + "//b/c", "child")
        await store.write(path + "/d", "file")
        await store.write("/abc", "sibling")
        await other.write(path, "other")
        assert await second.list() == ["a%_'中文", "a%_'中文/", "abc"]
        assert await second.list(path + "/") == ["b/", "d"]
        assert await second.exists(path + "/b")
        await store.delete(path)
        await store.delete(path)
        assert not await second.exists(path)
        assert await second.read("/abc") == "sibling"
        await store.delete("/")
        assert await store.list() == []
        assert await other.read(path) == "other"

    async def test_atomic_append_and_ranges(self, stores: tuple[SupabaseKnowledgeStore, ...]) -> None:
        first, second, _ = stores
        chunks = [f"🌐{i}é\n" for i in range(25)]
        offsets = await asyncio.gather(*(stores[i % 2].append("log", s) for i, s in enumerate(chunks)))
        expected = ""
        for offset, chunk in sorted(zip(offsets, chunks, strict=True)):
            assert offset == len(expected.encode())
            expected += chunk
        assert await second.read("log") == expected
        end = len(expected.encode())
        assert await first.append("log", "") == end
        assert await first.read_range("log", 0, 4) == "🌐"
        assert await first.read_range("log", end + 1) == ""
        assert await first.read_range("log", end, 10**30) == ""
        assert await first.read_range("log", -1) == "\n"
        assert await first.read_range("log", 8, 4) == ""
        assert await first.read_range("log", end - 1, end + 10) == "\n"
        with pytest.raises(UnicodeDecodeError):
            await first.read_range("log", 1, 4)

    async def test_pagination_and_payload(self, stores: tuple[SupabaseKnowledgeStore, ...]) -> None:
        store, second, _ = stores
        names = [f"{i:03}" for i in range(260)]
        for i in range(0, len(names), 10):
            await asyncio.gather(*(store.write(f"dir/{name}", "") for name in names[i : i + 10]))
        assert await second.list("/dir") == names
        content = "a\x00π" * 65536
        await store.write("large", content)
        assert await second.read("large") == content
        assert await second.read_range("large", 4) == content[3:]

    async def test_event_log_and_notifications(self, stores: tuple[SupabaseKnowledgeStore, ...]) -> None:
        first, second, _ = stores
        changes: asyncio.Queue[str] = asyncio.Queue()
        subscription = await first.on_change("/log", changes.put)
        stream_id = uuid4()
        event = ModelRequest([TextInput("こんにちは")])
        await EventLogWriter(second).persist(stream_id, [event])
        path = f"/log/{stream_id}.jsonl"
        assert await asyncio.wait_for(changes.get(), 5) == path
        assert [entry.data for entry in await EventLogWriter(first).load(stream_id)] == [event.to_dict()]
        await second.delete(path)
        assert await asyncio.wait_for(changes.get(), 5) == path
        await subscription.close()
        await subscription.close()
