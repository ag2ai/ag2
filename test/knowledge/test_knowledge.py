# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for KnowledgeStore, EventLogWriter, and bootstrapping."""

import asyncio
import json
import sqlite3
import sys
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import Self
from uuid import uuid4

import pytest

pytest.importorskip("watchdog")

from ag2 import Agent
from ag2.events import BaseEvent, ModelMessage, ModelRequest, ModelResponse, TaskCompleted, TextInput, UnknownEvent
from ag2.knowledge import (
    DefaultBootstrap,
    DiskKnowledgeStore,
    EventLogWriter,
    KnowledgeMutationScope,
    KnowledgePlugin,
    LockedKnowledgeStore,
    MemoryKnowledgeStore,
    SqliteKnowledgeStore,
)
from ag2.stream import MemoryStream
from ag2.testing import TestConfig


@pytest.mark.asyncio
class TestMemoryKnowledgeStore:
    async def test_read_write(self) -> None:
        store = MemoryKnowledgeStore()
        await store.write("/test.txt", "hello")
        assert await store.read("/test.txt") == "hello"

    @pytest.mark.parametrize("path", ["/drafts/./note.md", "/drafts/../note.md"])
    async def test_scoped_mutations_accept_literal_dot_segments(self, path: str) -> None:
        store = MemoryKnowledgeStore()
        scope = KnowledgeMutationScope("/log/")

        await store.write_scoped(path, "draft", scope=scope)
        assert await store.read(path) == "draft"

        await store.delete_scoped(path, scope=scope)
        assert await store.read(path) is None

    async def test_read_nonexistent(self) -> None:
        store = MemoryKnowledgeStore()
        assert await store.read("/missing.txt") is None

    async def test_list_root(self) -> None:
        store = MemoryKnowledgeStore()
        await store.write("/a.txt", "a")
        await store.write("/b/c.txt", "c")
        entries = await store.list("/")
        assert "a.txt" in entries
        assert "b/" in entries

    async def test_list_subdirectory(self) -> None:
        store = MemoryKnowledgeStore()
        await store.write("/log/stream-1.jsonl", "data1")
        await store.write("/log/stream-2.jsonl", "data2")
        entries = await store.list("/log/")
        assert entries == ["stream-1.jsonl", "stream-2.jsonl"]

    async def test_delete_file(self) -> None:
        store = MemoryKnowledgeStore()
        await store.write("/test.txt", "hello")
        await store.delete("/test.txt")
        assert await store.read("/test.txt") is None

    async def test_delete_directory(self) -> None:
        store = MemoryKnowledgeStore()
        await store.write("/dir/a.txt", "a")
        await store.write("/dir/b.txt", "b")
        await store.delete("/dir")
        assert await store.read("/dir/a.txt") is None
        assert await store.read("/dir/b.txt") is None

    async def test_exists(self) -> None:
        store = MemoryKnowledgeStore()
        await store.write("/test.txt", "hello")
        assert await store.exists("/test.txt") is True
        assert await store.exists("/missing.txt") is False

    async def test_exists_directory(self) -> None:
        store = MemoryKnowledgeStore()
        await store.write("/dir/file.txt", "data")
        assert await store.exists("/dir") is True

    async def test_path_normalization(self) -> None:
        store = MemoryKnowledgeStore()
        await store.write("no_leading_slash.txt", "data")
        assert await store.read("/no_leading_slash.txt") == "data"

    async def test_list_empty(self) -> None:
        store = MemoryKnowledgeStore()
        entries = await store.list("/")
        assert entries == []

    @pytest.mark.parametrize("resubscribe", [False, True])
    async def test_repeated_close_preserves_other_subscription(self, resubscribe: bool) -> None:
        store = MemoryKnowledgeStore()
        received: list[str] = []

        async def callback(path: str) -> None:
            received.append(path)

        old = await store.on_change("/watched", callback)
        if resubscribe:
            await old.close()
        active = await store.on_change("/watched", callback)

        await old.close()
        await old.close()
        await store.write("/watched/file.txt", "first")
        assert received == ["/watched/file.txt"]

        await active.close()
        await store.write("/watched/file.txt", "second")
        assert received == ["/watched/file.txt"]


def _raw_event(event: BaseEvent) -> UnknownEvent:
    cls = type(event)
    return UnknownEvent(type_name=f"{cls.__module__}.{cls.__qualname__}", data=event.to_dict())


@pytest.mark.asyncio
class TestEventLogWriter:
    async def test_persist_and_load(self) -> None:
        store = MemoryKnowledgeStore()
        writer = EventLogWriter(store)
        stream_id = uuid4()

        events = [
            ModelRequest([TextInput("hello")]),
            TaskCompleted(
                task_id="t1",
                agent_name="analyzer",
                objective="summarize",
                result="done",
                task_stream=MemoryStream().id,
            ),
        ]
        await writer.persist(stream_id, events)

        assert await writer.load(stream_id) == [_raw_event(event) for event in events]

    async def test_persist_dropped_segments(self) -> None:
        store = MemoryKnowledgeStore()
        writer = EventLogWriter(store)
        stream_id = uuid4()

        # Simulate two compaction drops + final persist
        dropped1 = [ModelRequest([TextInput("old-1")])]
        dropped2 = [ModelRequest([TextInput("old-2")])]
        final = [ModelRequest([TextInput("recent")])]

        await writer.persist_dropped(stream_id, dropped1)
        await writer.persist_dropped(stream_id, dropped2)
        await writer.persist(stream_id, final)

        # Load should return all in order: dropped-1, dropped-2, final
        assert await writer.load(stream_id) == [_raw_event(event) for event in [*dropped1, *dropped2, *final]]

    async def test_persist_dropped_multiple_writers_no_overwrite(self) -> None:
        """Multiple EventLogWriter instances must not overwrite each other's segments.

        This is the fix for Bug A: segment counter was per-instance, causing
        the second writer to reuse segment number 1 and overwrite the first.
        """
        store = MemoryKnowledgeStore()
        stream_id = uuid4()

        first, second, final = [ModelRequest([TextInput(text)]) for text in ("batch-1", "batch-2", "final")]

        # Separate compactions and final persist use separate writers.
        await EventLogWriter(store).persist_dropped(stream_id, [first])
        await EventLogWriter(store).persist_dropped(stream_id, [second])
        await EventLogWriter(store).persist(stream_id, [final])

        assert await EventLogWriter(store).load(stream_id) == [_raw_event(event) for event in (first, second, final)]

    async def test_persist_dropped_after_gap_uses_max_plus_one(self) -> None:
        store = MemoryKnowledgeStore()
        writer = EventLogWriter(store)
        stream_id = uuid4()
        first, second, third, final = [
            ModelRequest([TextInput(text)]) for text in ("batch-1", "batch-2", "batch-3", "final")
        ]

        await writer.persist_dropped(stream_id, [first])
        await writer.persist_dropped(stream_id, [second])

        # Simulate cleanup/retention removing the earliest segment.
        await store.delete(f"/log/{stream_id}.dropped-1.jsonl")

        await writer.persist_dropped(stream_id, [third])
        await writer.persist(stream_id, [final])

        entries = await store.list("/log/")
        assert f"{stream_id}.dropped-2.jsonl" in entries
        assert f"{stream_id}.dropped-3.jsonl" in entries
        assert f"{stream_id}.dropped-1.jsonl" not in entries

        assert await writer.load(stream_id) == [_raw_event(event) for event in (second, third, final)]

    @pytest.mark.parametrize("junk", ["abc", "1x", "²"])
    async def test_non_integer_segment_names_are_ignored(self, junk: str) -> None:
        store = MemoryKnowledgeStore()
        writer = EventLogWriter(store)
        stream_id = uuid4()

        first, second, final = [ModelRequest([TextInput(text)]) for text in ("batch-1", "batch-2", "final")]
        await writer.persist_dropped(stream_id, [first])
        await store.write(f"/log/{stream_id}.dropped-{junk}.jsonl", "not an event log")

        await writer.persist_dropped(stream_id, [second])
        await writer.persist(stream_id, [final])

        assert await writer.load(stream_id) == [_raw_event(event) for event in (first, second, final)]

    async def test_segments_load_in_numeric_order(self) -> None:
        store = MemoryKnowledgeStore()
        writer = EventLogWriter(store)
        stream_id = uuid4()

        events = [ModelRequest([TextInput(f"batch-{i}")]) for i in range(1, 11)]
        for event in events:
            await writer.persist_dropped(stream_id, [event])

        assert f"{stream_id}.dropped-10.jsonl" in await store.list("/log/")
        assert await writer.load(stream_id) == [_raw_event(event) for event in events]

    async def test_load_empty(self) -> None:
        store = MemoryKnowledgeStore()
        writer = EventLogWriter(store)
        assert await writer.load(uuid4()) == []

    async def test_load_preserves_unrecognized_type_label(self) -> None:
        store = MemoryKnowledgeStore()
        # Write a record with a non-existent event type
        stream_id = uuid4()
        record = json.dumps({"type": "nonexistent.module.FakeEvent", "data": {"key": "val"}})
        await store.write(f"/log/{stream_id}.jsonl", record)

        writer = EventLogWriter(store)
        assert await writer.load(stream_id) == [
            UnknownEvent(type_name="nonexistent.module.FakeEvent", data={"key": "val"})
        ]

    @pytest.mark.parametrize("dropped", [False, True], ids=["final", "dropped"])
    async def test_rearchiving_raw_events_preserves_the_original_envelopes(self, dropped: bool) -> None:
        store = MemoryKnowledgeStore()
        writer = EventLogWriter(store)
        expected = [
            UnknownEvent(type_name="ag2.events.types.ModelMessage", data={"content": "archived"}),
            UnknownEvent(type_name="example.events.Note", data={"items": ["original", {"detail": True}]}),
        ]
        records = [{"type": event.type_name, "data": event.data} for event in expected]
        stream_id = uuid4()
        await store.write(f"/log/{stream_id}.jsonl", "\n".join(json.dumps(record) for record in records))
        loaded = await writer.load(stream_id)
        assert loaded == expected

        for _ in range(2):
            stream_id = uuid4()
            if dropped:
                await writer.persist_dropped(stream_id, loaded)
            else:
                await writer.persist(stream_id, loaded)
            suffix = ".dropped-1" if dropped else ""
            content = await store.read(f"/log/{stream_id}{suffix}.jsonl")
            assert content is not None
            assert [json.loads(line) for line in content.splitlines()] == records
            loaded = await writer.load(stream_id)
            assert loaded == expected

    async def test_load_skips_malformed_lines_and_invalid_envelopes(self) -> None:
        store = MemoryKnowledgeStore()
        writer = EventLogWriter(store)
        stream_id = uuid4()
        path = f"/log/{stream_id}.jsonl"
        event = ModelMessage("after invalid records")
        await writer.persist(stream_id, [event])
        line = await store.read(path)
        assert line is not None
        await store.write(path, "\n".join(["not JSON", "[]", '{"type":"unknown","data":null}', line]))
        assert await writer.load(stream_id) == [_raw_event(event)]

    async def test_invalid_nested_marker_preserves_raw_event(self) -> None:
        store = MemoryKnowledgeStore()
        stream_id = uuid4()
        event_type = f"{ModelMessage.__module__}.{ModelMessage.__qualname__}"
        data = {"content": "ok", "metadata": {"label": {"__uuid__": []}}}
        await store.write(f"/log/{stream_id}.jsonl", json.dumps({"type": event_type, "data": data}))

        writer = EventLogWriter(store)
        assert await writer.load(stream_id) == [UnknownEvent(type_name=event_type, data=data)]

    async def test_unmarked_event_is_not_reconstructed_at_either_depth(self) -> None:
        store = MemoryKnowledgeStore()
        stream_id = uuid4()
        event = _CustomLogEvent(content="unmarked")
        nested = ModelMessage("test", metadata={"event": event})
        await EventLogWriter(store).persist(stream_id, [event, nested])

        assert await EventLogWriter(store).load(stream_id) == [_raw_event(event), _raw_event(nested)]


class _CustomLogEvent(BaseEvent):
    content: str


@pytest.mark.asyncio
class TestDefaultBootstrap:
    async def test_creates_standard_layout(self) -> None:
        store = MemoryKnowledgeStore()
        # Agent writes sentinel before calling bootstrap, so simulate that
        await store.write("/.initialized", "test-agent")
        bootstrap = DefaultBootstrap()
        await bootstrap.bootstrap(store, "test-agent")

        assert await store.exists("/.initialized")
        assert await store.exists("/SKILL.md")
        assert await store.exists("/log/SKILL.md")
        assert await store.exists("/artifacts/SKILL.md")
        assert await store.exists("/memory/SKILL.md")

        root_skill = await store.read("/SKILL.md")
        assert root_skill is not None
        assert "test-agent" in root_skill

    async def test_sentinel_prevents_rebootstrap(self) -> None:
        store = MemoryKnowledgeStore()
        # Agent writes sentinel before calling bootstrap
        await store.write("/.initialized", "agent-1")
        bootstrap = DefaultBootstrap()
        await bootstrap.bootstrap(store, "agent-1")

        # Overwrite a file
        await store.write("/SKILL.md", "custom content")

        # Sentinel exists, so a second bootstrap should be skipped by caller logic
        assert await store.exists("/.initialized")
        # (The Agent checks this before calling bootstrap)

    async def test_does_not_write_sentinel(self) -> None:
        """``DefaultBootstrap`` writes SKILL.md files but not ``/.initialized``.

        The sentinel is owned by the knowledge scope (it writes it before
        calling bootstrap, see ``ag2.knowledge._maintenance``).
        """
        store = MemoryKnowledgeStore()
        await DefaultBootstrap().bootstrap(store, "test-agent")

        assert await store.exists("/SKILL.md")
        assert not await store.exists("/.initialized")


@pytest.mark.asyncio
class TestAgentBootstrapsOnce:
    """End-to-end: a real Agent only bootstraps the store once."""

    async def test_concurrent_asks_bootstrap_once(self) -> None:
        class _CountingBootstrap:
            def __init__(self) -> None:
                self.calls = 0

            async def bootstrap(self, store, actor_name: str) -> None:
                self.calls += 1
                await store.write("/SKILL.md", f"bootstrapped by {actor_name}")

        store = MemoryKnowledgeStore()
        counter = _CountingBootstrap()
        agent = Agent(
            "booter",
            config=TestConfig(
                ModelResponse(ModelMessage("ok-1")),
                ModelResponse(ModelMessage("ok-2")),
                ModelResponse(ModelMessage("ok-3")),
            ),
            plugins=[KnowledgePlugin(store=store, bootstrap=counter)],
        )

        await asyncio.gather(
            agent.ask("hi", stream=MemoryStream()),
            agent.ask("hi", stream=MemoryStream()),
            agent.ask("hi", stream=MemoryStream()),
        )

        assert counter.calls == 1
        assert await store.exists("/.initialized")

    async def test_existing_sentinel_skips_bootstrap(self) -> None:
        class _CountingBootstrap:
            def __init__(self) -> None:
                self.calls = 0

            async def bootstrap(self, store, actor_name: str) -> None:
                self.calls += 1

        store = MemoryKnowledgeStore()
        await store.write("/.initialized", "prior-agent")

        counter = _CountingBootstrap()
        agent = Agent(
            "later",
            config=TestConfig(ModelResponse(ModelMessage("ok"))),
            plugins=[KnowledgePlugin(store=store, bootstrap=counter)],
        )
        await agent.ask("hi")

        assert counter.calls == 0


@pytest.mark.skipif(sys.platform == "win32", reason="DiskKnowledgeStore is POSIX-only")
@pytest.mark.asyncio
class TestDiskKnowledgeStore:
    async def test_read_write(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        await store.write("/test.txt", "hello")
        assert await store.read("/test.txt") == "hello"
        assert (tmp_path / "test.txt").read_text() == "hello"

    async def test_scoped_mutations_stay_on_the_store_mount(self) -> None:
        if sys.platform != "linux":
            pytest.skip("requires a Linux /dev/shm mount")
        mount = Path("/dev/shm")
        if not mount.is_mount():
            pytest.skip("/dev/shm is not mounted")
        root = mount.parent
        scope = KnowledgeMutationScope(f"/{uuid4()}/")
        with TemporaryDirectory(dir=mount) as tmp:
            workspace = Path(tmp)
            local_store = DiskKnowledgeStore(workspace)
            await local_store.write_scoped("/notes/draft.md", "draft", scope=scope)
            mounted_store = DiskKnowledgeStore(root)
            note = "/" + (workspace / "notes/draft.md").relative_to(root).as_posix()
            notes = "/" + (workspace / "notes").relative_to(root).as_posix()
            with pytest.raises(PermissionError, match="cross mounts"):
                await mounted_store.write_scoped(note, "new", scope=scope)
            with pytest.raises(PermissionError, match="cross mounts"):
                await mounted_store.delete_scoped(notes, scope=scope)
            assert await local_store.read("/notes/draft.md") == "draft"

    async def test_read_preserves_line_endings(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        payload = "first\r\nsecond\rthird\n"
        await store.write("/crlf.txt", payload)
        assert (tmp_path / "crlf.txt").read_bytes() == payload.encode("utf-8")
        assert await store.read("/crlf.txt") == payload
        assert await store.read_range("/crlf.txt", 0) == payload

    async def test_read_preserves_appended_line_endings(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        await store.append("/log.txt", "a\r\n")
        offset = await store.append("/log.txt", "b\r")
        assert await store.read("/log.txt") == "a\r\nb\r"
        assert await store.read_range("/log.txt", offset) == "b\r"

    async def test_persists_across_reopens(self, tmp_path: Path) -> None:
        store1 = DiskKnowledgeStore(str(tmp_path))
        await store1.write("/hello.txt", "world")

        store2 = DiskKnowledgeStore(str(tmp_path))
        assert await store2.read("/hello.txt") == "world"

    async def test_read_nonexistent(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        assert await store.read("/missing.txt") is None

    async def test_write_creates_parent_directories(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        await store.write("/a/b/c/deep.txt", "data")
        assert (tmp_path / "a" / "b" / "c" / "deep.txt").read_text() == "data"
        assert await store.read("/a/b/c/deep.txt") == "data"

    async def test_list_root_marks_directories(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        await store.write("/a.txt", "a")
        await store.write("/sub/b.txt", "b")
        entries = await store.list("/")
        assert "a.txt" in entries
        assert "sub/" in entries

    async def test_list_nonexistent_returns_empty(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        assert await store.list("/missing") == []

    async def test_delete_file(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        await store.write("/test.txt", "hello")
        await store.delete("/test.txt")
        assert not (tmp_path / "test.txt").exists()
        assert await store.read("/test.txt") is None

    async def test_delete_file_prunes_empty_parent_directories(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        await store.write("/dir/a.txt", "a")
        await store.delete("/dir/a.txt")
        assert await store.list("/") == []
        assert await store.exists("/dir") is False

        await store.write("/a/b/c/deep.txt", "x")
        await store.delete("/a/b/c/deep.txt")
        assert await store.list("/") == []
        assert await store.exists("/a") is False
        assert await store.exists("/a/b") is False

    async def test_delete_file_keeps_non_empty_parent_directories(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        await store.write("/dir/sub/a.txt", "a")
        await store.write("/dir/b.txt", "b")
        await store.delete("/dir/sub/a.txt")
        assert await store.exists("/dir/sub") is False
        assert await store.read("/dir/b.txt") == "b"

    async def test_delete_directory_prunes_empty_parent_directories(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        await store.write("/a/b/c/x.txt", "x")
        await store.delete("/a/b/c")
        assert await store.list("/") == []

    async def test_delete_never_removes_store_root(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        await store.write("/a.txt", "a")
        await store.delete("/a.txt")
        assert await store.exists("/") is True
        await store.write("/b.txt", "b")
        assert await store.list("/") == ["b.txt"]

    async def test_delete_directory_recursively(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        await store.write("/dir/a.txt", "a")
        await store.write("/dir/sub/b.txt", "b")
        await store.delete("/dir")
        assert not (tmp_path / "dir").exists()
        assert await store.exists("/dir") is False

    async def test_delete_missing_is_noop(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        await store.delete("/never-existed.txt")  # should not raise

    async def test_exists(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        await store.write("/test.txt", "hello")
        assert await store.exists("/test.txt") is True
        assert await store.exists("/missing.txt") is False

    async def test_append_returns_offset(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        first = await store.append("/log.jsonl", "line1\n")
        second = await store.append("/log.jsonl", "line2\n")
        assert first == 0
        assert second == len(b"line1\n")
        assert (tmp_path / "log.jsonl").read_text() == "line1\nline2\n"

    async def test_read_range(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        await store.write("/data.txt", "hello world")
        assert await store.read_range("/data.txt", 0, 5) == "hello"
        assert await store.read_range("/data.txt", 6, None) == "world"
        assert await store.read_range("/data.txt", 6) == "world"

    async def test_read_range_missing_file(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        assert await store.read_range("/missing.txt", 0, 10) == ""

    async def test_path_traversal_blocked(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        root.mkdir()
        store = DiskKnowledgeStore(str(root))
        with pytest.raises(ValueError, match="Path traversal"):
            await store.write("/../escape.txt", "x")

    async def test_sibling_directory_sharing_root_prefix_blocked(self, tmp_path: Path) -> None:
        root = tmp_path / "store"
        root.mkdir()
        sibling = tmp_path / "store_evil"
        sibling.mkdir()
        (sibling / "secret.txt").write_text("secret")
        store = DiskKnowledgeStore(str(root))
        with pytest.raises(ValueError, match="Path traversal"):
            await store.read("/../store_evil/secret.txt")

    async def test_on_change_fires_on_write(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        received: list[str] = []
        event = asyncio.Event()

        async def callback(path: str) -> None:
            received.append(path)
            event.set()

        sub = await store.on_change("/watched", callback)
        try:
            await store.write("/watched/file.txt", "hello")
            # watchdog delivers asynchronously via a background thread
            try:
                await asyncio.wait_for(event.wait(), timeout=5.0)
            except TimeoutError:
                pytest.skip("watchdog backend did not deliver event in time")
            assert any("file.txt" in p for p in received)
        finally:
            await sub.close()

    async def test_on_change_on_missing_file_path_keeps_it_writable(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))

        async def callback(path: str) -> None:
            pass

        sub = await store.on_change("/memory/working.md", callback)
        try:
            assert not (tmp_path / "memory" / "working.md").exists()
            await store.write("/memory/working.md", "hello")
            assert (tmp_path / "memory" / "working.md").is_file()
            assert await store.read("/memory/working.md") == "hello"
        finally:
            await sub.close()

    async def test_on_change_on_existing_file_path_leaves_it_untouched(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        await store.write("/notes.md", "original")

        async def callback(path: str) -> None:
            pass

        sub = await store.on_change("/notes.md", callback)
        try:
            assert (tmp_path / "notes.md").is_file()
            assert await store.read("/notes.md") == "original"
        finally:
            await sub.close()

    async def test_on_change_on_file_path_only_fires_for_that_file(self, tmp_path: Path) -> None:
        store = DiskKnowledgeStore(str(tmp_path))
        received: list[str] = []
        event = asyncio.Event()

        async def callback(path: str) -> None:
            received.append(path)
            if path == "/memory/working.md":
                event.set()

        sub = await store.on_change("/memory/working.md", callback)
        try:
            # sibling events arrive before the target's, so they would be in `received` by then
            await store.write("/memory/other.md", "ignored")
            await store.write("/memory/working.md.bak", "ignored")
            await store.write("/memory/working.md", "hello")
            # watchdog delivers asynchronously via a background thread
            await asyncio.wait_for(event.wait(), timeout=10.0)
            assert set(received) == {"/memory/working.md"}
        finally:
            await sub.close()


@pytest.mark.asyncio
class TestSqliteKnowledgeStore:
    async def test_read_write(self, tmp_path: Path) -> None:
        store = SqliteKnowledgeStore(str(tmp_path / "store.db"))
        try:
            await store.write("/test.txt", "hello")
            assert await store.read("/test.txt") == "hello"
        finally:
            store.close()

    async def test_read_nonexistent(self, tmp_path: Path) -> None:
        store = SqliteKnowledgeStore(str(tmp_path / "store.db"))
        try:
            assert await store.read("/missing.txt") is None
        finally:
            store.close()

    async def test_list_root_and_subdirectory(self, tmp_path: Path) -> None:
        store = SqliteKnowledgeStore(str(tmp_path / "store.db"))
        try:
            await store.write("/a.txt", "a")
            await store.write("/dir/b.txt", "b")
            await store.write("/dir/c.txt", "c")
            root = await store.list("/")
            assert "a.txt" in root
            assert "dir/" in root
            sub = await store.list("/dir/")
            assert sub == ["b.txt", "c.txt"]
        finally:
            store.close()

    async def test_delete_file_and_directory(self, tmp_path: Path) -> None:
        store = SqliteKnowledgeStore(str(tmp_path / "store.db"))
        try:
            await store.write("/file.txt", "x")
            await store.write("/dir/a.txt", "a")
            await store.write("/dir/b.txt", "b")
            await store.delete("/file.txt")
            await store.delete("/dir")
            assert await store.read("/file.txt") is None
            assert await store.read("/dir/a.txt") is None
            assert await store.read("/dir/b.txt") is None
        finally:
            store.close()

    async def test_exists_file_and_directory(self, tmp_path: Path) -> None:
        store = SqliteKnowledgeStore(str(tmp_path / "store.db"))
        try:
            await store.write("/dir/file.txt", "x")
            assert await store.exists("/dir/file.txt") is True
            assert await store.exists("/dir") is True
            assert await store.exists("/missing.txt") is False
        finally:
            store.close()

    async def test_append_returns_offset(self, tmp_path: Path) -> None:
        store = SqliteKnowledgeStore(str(tmp_path / "store.db"))
        try:
            first = await store.append("/log.jsonl", "line1\n")
            first_version = (await store.list_versions_under("/log.jsonl"))["/log.jsonl"]
            second = await store.append("/log.jsonl", "line2\n")
            second_version = (await store.list_versions_under("/log.jsonl"))["/log.jsonl"]
            assert first == 0
            assert second == len(b"line1\n")
            assert second_version > first_version
            assert await store.read("/log.jsonl") == "line1\nline2\n"
        finally:
            store.close()

    async def test_read_range(self, tmp_path: Path) -> None:
        store = SqliteKnowledgeStore(str(tmp_path / "store.db"))
        try:
            await store.write("/data.txt", "hello world")
            assert await store.read_range("/data.txt", 0, 5) == "hello"
            assert await store.read_range("/data.txt", 6, None) == "world"
            assert await store.read_range("/data.txt", 100, 200) == ""
            assert await store.read_range("/missing.txt", 0, 10) == ""
        finally:
            store.close()

    async def test_list_versions_under_bumps_per_write(self, tmp_path: Path) -> None:
        store = SqliteKnowledgeStore(str(tmp_path / "store.db"))
        try:
            await store.write("/a.txt", "v1")
            await store.write("/dir/b.txt", "v1")
            snapshot1 = await store.list_versions_under("/")
            assert set(snapshot1.keys()) == {"/a.txt", "/dir/b.txt"}

            await store.write("/a.txt", "v2")
            snapshot2 = await store.list_versions_under("/")
            assert snapshot2["/a.txt"] > snapshot1["/a.txt"]
            assert snapshot2["/dir/b.txt"] == snapshot1["/dir/b.txt"]

            scoped = await store.list_versions_under("/dir")
            assert set(scoped.keys()) == {"/dir/b.txt"}
        finally:
            store.close()

    async def test_on_change_detects_rewrite_after_initial_write(self, tmp_path: Path) -> None:
        path = "/watched.txt"
        store = SqliteKnowledgeStore(str(tmp_path / "store.db"), poll_interval_s=0.05)
        await store.write(path, "initial")
        received: list[str] = []
        changed = asyncio.Event()

        async def callback(changed_path: str) -> None:
            received.append(changed_path)
            changed.set()

        subscription = await store.on_change(path, callback)
        try:
            await store.write(path, "updated")
            await asyncio.wait_for(changed.wait(), timeout=2.0)
            assert received == [path]
        finally:
            await subscription.close()
            store.close()

    async def test_list_versions_under_increments_across_store_instances(self, tmp_path: Path) -> None:
        database = str(tmp_path / "store.db")
        first = SqliteKnowledgeStore(database)
        second = SqliteKnowledgeStore(database)
        path = "/shared.txt"
        try:
            await first.write(path, "initial")
            await second.read(path)
            await first.write(path, "first update")
            await first.write(path, "second update")
            before = (await first.list_versions_under(path))[path]

            await second.write(path, "third update")

            after = (await first.list_versions_under(path))[path]
            assert after > before
        finally:
            first.close()
            second.close()

    async def test_list_versions_under_keeps_increasing_after_delete_and_reopen(self, tmp_path: Path) -> None:
        database = str(tmp_path / "store.db")
        store = SqliteKnowledgeStore(database)
        path = "/recreated.txt"
        try:
            await store.write(path, "initial")
            before = (await store.list_versions_under(path))[path]

            await store.delete(path)
            store.close()
            store = SqliteKnowledgeStore(database)
            await store.write(path, "recreated")

            after = (await store.list_versions_under(path))[path]
            assert after > before
        finally:
            store.close()

    async def test_initializes_version_counter_from_existing_database(self, tmp_path: Path) -> None:
        database = tmp_path / "store.db"
        with sqlite3.connect(database) as connection:
            connection.execute(
                "CREATE TABLE entries ("
                "path TEXT PRIMARY KEY, content BLOB NOT NULL, version INTEGER NOT NULL DEFAULT 0)"
            )
            connection.execute(
                "INSERT INTO entries (path, content, version) VALUES (?, ?, ?)",
                ("/existing.txt", b"existing", 41),
            )

        store = SqliteKnowledgeStore(database)
        try:
            await store.write("/existing.txt", "updated")
            versions = await store.list_versions_under("/")
            assert versions["/existing.txt"] == 42
        finally:
            store.close()

    async def test_underscore_prefix_does_not_match_sibling(self, tmp_path: Path) -> None:
        store = SqliteKnowledgeStore(str(tmp_path / "store.db"))
        try:
            await store.write("/skills/codeXreview/notes.md", "sibling")
            assert await store.exists("/skills/code_review") is False
            assert await store.list("/skills/code_review") == []
            await store.delete("/skills/code_review")
            assert await store.read("/skills/codeXreview/notes.md") == "sibling"

            await store.write("/skills/code_review/notes.md", "real")
            assert await store.exists("/skills/code_review") is True
            assert await store.list("/skills/code_review") == ["notes.md"]
            await store.delete("/skills/code_review")
            assert await store.read("/skills/code_review/notes.md") is None
            assert await store.read("/skills/codeXreview/notes.md") == "sibling"
        finally:
            store.close()

    async def test_percent_prefix_does_not_match_sibling(self, tmp_path: Path) -> None:
        store = SqliteKnowledgeStore(str(tmp_path / "store.db"))
        try:
            await store.write("/pct/100X_done/sibling.md", "sibling")
            assert await store.list("/pct/100%_done") == []
            assert await store.exists("/pct/100%_done") is False
            await store.delete("/pct/100%_done")
            assert await store.read("/pct/100X_done/sibling.md") == "sibling"

            await store.write("/pct/100%_done/real.md", "real")
            assert await store.list("/pct/100%_done") == ["real.md"]
        finally:
            store.close()

    async def test_prefix_match_is_case_sensitive(self, tmp_path: Path) -> None:
        store = SqliteKnowledgeStore(str(tmp_path / "store.db"))
        try:
            await store.write("/docs/readme.md", "hello")
            assert await store.list("/Docs") == []
            assert await store.exists("/Docs") is False
            await store.delete("/Docs")
            assert await store.read("/docs/readme.md") == "hello"
            assert await store.list("/docs") == ["readme.md"]
        finally:
            store.close()

    @pytest.mark.parametrize(
        ("prefix", "real", "sibling"),
        [
            ("/skills/code_review", "/skills/code_review/notes.md", "/skills/codeXreview/notes.md"),
            ("/pct/100%_done", "/pct/100%_done/notes.md", "/pct/100X_done/notes.md"),
            ("/docs", "/docs/notes.md", "/Docs/notes.md"),
            ("/café_menu", "/café_menu/notes.md", "/caféXmenu/notes.md"),
        ],
    )
    async def test_list_versions_under_matches_prefix_literally(
        self, tmp_path: Path, prefix: str, real: str, sibling: str
    ) -> None:
        store = SqliteKnowledgeStore(str(tmp_path / "store.db"))
        try:
            await store.write(real, "real")
            await store.write(sibling, "sibling")
            versions = await store.list_versions_under(prefix)
            assert set(versions.keys()) == {real}
        finally:
            store.close()

    async def test_root_prefix_lists_every_entry(self, tmp_path: Path) -> None:
        store = SqliteKnowledgeStore(str(tmp_path / "store.db"))
        try:
            await store.write("/a_b/one.md", "1")
            await store.write("/aXb/two.md", "2")
            assert await store.list("/") == ["aXb/", "a_b/"]
            assert set((await store.list_versions_under("/")).keys()) == {"/a_b/one.md", "/aXb/two.md"}
        finally:
            store.close()

    async def test_on_change_polling(self, tmp_path: Path) -> None:
        store = SqliteKnowledgeStore(str(tmp_path / "store.db"), poll_interval_s=0.05)
        received: list[str] = []
        event = asyncio.Event()

        async def callback(path: str) -> None:
            received.append(path)
            event.set()

        sub = await store.on_change("/watched", callback)
        try:
            await store.write("/watched/file.txt", "hello")
            await asyncio.wait_for(event.wait(), timeout=2.0)
            assert "/watched/file.txt" in received
        finally:
            await sub.close()
            store.close()

    async def test_close_is_idempotent(self, tmp_path: Path) -> None:
        store = SqliteKnowledgeStore(str(tmp_path / "store.db"))
        store.close()
        store.close()  # should not raise

    async def test_persistence_across_instances(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "store.db")
        store1 = SqliteKnowledgeStore(db_path)
        await store1.write("/persisted.txt", "survives")
        store1.close()

        store2 = SqliteKnowledgeStore(db_path)
        try:
            assert await store2.read("/persisted.txt") == "survives"
        finally:
            store2.close()

    async def test_concurrent_reads_and_writes_do_not_corrupt_connection(self, tmp_path: Path) -> None:
        """Interleaved reads and writes share one connection and must serialize.

        The single ``sqlite3.connect(check_same_thread=False)`` connection is
        dispatched across the default executor's thread pool. Without the
        ``asyncio.Lock`` on the read paths a concurrent read and write land on
        the connection at the same time and sqlite3 misbehaves — either raising
        ``sqlite3.InterfaceError: bad parameter or other API misuse`` or leaving
        a cursor wedged so sibling executor threads block forever. Hammer the
        store with ~200 interleaved operations on one instance to catch it.

        The whole storm is wrapped in ``asyncio.wait_for`` so a corrupted
        connection surfaces as a deterministic failure (``TimeoutError`` or the
        raised ``InterfaceError``) instead of hanging the suite.
        """
        store = SqliteKnowledgeStore(str(tmp_path / "store.db"))
        try:
            ops: list[Awaitable[object]] = []
            for i in range(50):
                path = f"/t/{i}"
                ops.append(store.write(path, f"value-{i}"))
                ops.append(store.read(path))
                ops.append(store.exists(path))
                ops.append(store.list("/t/"))
            # gather does not swallow exceptions here; an InterfaceError from
            # any interleaving propagates and fails the test. wait_for guards
            # against the wedged-connection hang the bug can also produce.
            await asyncio.wait_for(asyncio.gather(*ops), timeout=15.0)

            # Store is still consistent after the storm.
            assert await store.read("/t/0") == "value-0"
            assert await store.read("/t/49") == "value-49"
            assert await store.exists("/t/25") is True
            listing = await store.list("/t/")
            assert len(listing) == 50
        finally:
            store.close()


class _FakeLock:
    """Minimal Lock protocol implementation for LockedKnowledgeStore tests."""

    def __init__(self) -> None:
        self.acquired: list[tuple[str, float]] = []
        self.released: list[str] = []
        self.acquire_result = True

    async def acquire(self, name: str, ttl: float) -> bool:
        self.acquired.append((name, ttl))
        return self.acquire_result

    async def release(self, name: str) -> None:
        self.released.append(name)


class _ExplodingStore(MemoryKnowledgeStore):
    """A store whose writes fail, to check the lock is released on an inner error."""

    async def write(self, path: str, content: str) -> None:
        raise ValueError("boom")


class _PausedText(str):
    _started: Callable[[], object]
    _resume: Event

    def __new__(cls, started: Callable[[], object], resume: Event) -> Self:
        text = super().__new__(cls, "scoped")
        text._started = started
        text._resume = resume
        return text

    def encode(self, encoding: str = "utf-8", errors: str = "strict") -> bytes:
        self._started()
        if not self._resume.wait(timeout=5):
            raise TimeoutError("Test did not resume the write")
        return super().encode(encoding, errors)


@pytest.mark.skipif(sys.platform == "win32", reason="DiskKnowledgeStore is POSIX-only")
@pytest.mark.asyncio
class TestLockedScopedDiskMutations:
    async def test_cancellation_discards_a_queued_write(self, tmp_path: Path) -> None:
        inner = DiskKnowledgeStore(tmp_path)
        lock = _FakeLock()
        store = LockedKnowledgeStore(inner, lock)
        scope = KnowledgeMutationScope("/log/")
        loop = asyncio.get_running_loop()
        resume = Event()

        with ThreadPoolExecutor(max_workers=1) as pool:
            loop.set_default_executor(pool)
            occupying_worker = loop.run_in_executor(None, resume.wait, 5)
            writer = asyncio.create_task(store.write_scoped("/note.md", "scoped", scope=scope))
            try:
                await asyncio.sleep(0)
                assert lock.acquired == [("store:write:/note.md", 30.0)]
                writer.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(writer, timeout=1)
                assert lock.released == ["store:write:/note.md"]
            finally:
                resume.set()
                await occupying_worker

        assert await store.read("/note.md") is None

    async def test_cancellation_keeps_a_running_write_serialized(self, tmp_path: Path) -> None:
        inner = DiskKnowledgeStore(tmp_path)
        lock = _FakeLock()
        store = LockedKnowledgeStore(inner, lock)
        scope = KnowledgeMutationScope("/log/")
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        resume = Event()
        text = _PausedText(partial(loop.call_soon_threadsafe, started.set), resume)
        writer = asyncio.create_task(store.write_scoped("/note.md", text, scope=scope))
        try:
            await asyncio.wait_for(started.wait(), timeout=3)
            writer.cancel()
            reader = asyncio.create_task(inner.read("/note.md"))
            next_writer = asyncio.create_task(inner.write("/note.md", "next"))
            await asyncio.sleep(0)
            assert lock.released == []
            assert not writer.done()
            assert not reader.done()
            assert not next_writer.done()
        finally:
            resume.set()

        with pytest.raises(asyncio.CancelledError):
            await writer
        assert await reader == "scoped"
        await next_writer
        assert await inner.read("/note.md") == "next"
        assert lock.released == ["store:write:/note.md"]


@pytest.mark.asyncio
class TestLockedKnowledgeStore:
    async def test_read_bypasses_lock(self) -> None:
        inner = MemoryKnowledgeStore()
        await inner.write("/test.txt", "data")
        lock = _FakeLock()
        locked = LockedKnowledgeStore(inner, lock)

        assert await locked.read("/test.txt") == "data"
        assert lock.acquired == []

    async def test_write_acquires_and_releases(self) -> None:
        inner = MemoryKnowledgeStore()
        lock = _FakeLock()
        locked = LockedKnowledgeStore(inner, lock)

        await locked.write("/test.txt", "hello")

        assert lock.acquired == [("store:write:/test.txt", 30.0)]
        assert lock.released == ["store:write:/test.txt"]
        assert await inner.read("/test.txt") == "hello"

    async def test_write_raises_when_lock_unavailable(self) -> None:
        inner = MemoryKnowledgeStore()
        lock = _FakeLock()
        lock.acquire_result = False
        locked = LockedKnowledgeStore(inner, lock)

        with pytest.raises(RuntimeError, match="Failed to acquire write lock"):
            await locked.write("/test.txt", "hello")
        assert lock.released == []
        assert await inner.read("/test.txt") is None

    async def test_write_releases_on_inner_exception(self) -> None:
        lock = _FakeLock()
        locked = LockedKnowledgeStore(_ExplodingStore(), lock)

        with pytest.raises(ValueError, match="boom"):
            await locked.write("/test.txt", "hello")
        assert lock.released == ["store:write:/test.txt"]

    async def test_delete_acquires_and_releases(self) -> None:
        inner = MemoryKnowledgeStore()
        await inner.write("/test.txt", "data")
        lock = _FakeLock()
        locked = LockedKnowledgeStore(inner, lock)

        await locked.delete("/test.txt")
        assert lock.acquired == [("store:write:/test.txt", 30.0)]
        assert lock.released == ["store:write:/test.txt"]
        assert await inner.read("/test.txt") is None

    async def test_delete_raises_when_lock_unavailable(self) -> None:
        inner = MemoryKnowledgeStore()
        lock = _FakeLock()
        lock.acquire_result = False
        locked = LockedKnowledgeStore(inner, lock)

        with pytest.raises(RuntimeError, match="Failed to acquire delete lock"):
            await locked.delete("/test.txt")

    async def test_append_acquires_and_returns_offset(self) -> None:
        inner = MemoryKnowledgeStore()
        lock = _FakeLock()
        locked = LockedKnowledgeStore(inner, lock)

        first = await locked.append("/log.jsonl", "line1\n")
        second = await locked.append("/log.jsonl", "line2\n")

        assert first == 0
        assert second == len(b"line1\n")
        assert lock.acquired == [
            ("store:write:/log.jsonl", 30.0),
            ("store:write:/log.jsonl", 30.0),
        ]
        assert lock.released == [
            "store:write:/log.jsonl",
            "store:write:/log.jsonl",
        ]

    async def test_append_raises_when_lock_unavailable(self) -> None:
        inner = MemoryKnowledgeStore()
        lock = _FakeLock()
        lock.acquire_result = False
        locked = LockedKnowledgeStore(inner, lock)

        with pytest.raises(RuntimeError, match="Failed to acquire append lock"):
            await locked.append("/log.jsonl", "line1\n")

    async def test_read_list_exists_read_range_bypass_lock(self) -> None:
        inner = MemoryKnowledgeStore()
        await inner.write("/dir/a.txt", "hello")
        lock = _FakeLock()
        locked = LockedKnowledgeStore(inner, lock)

        assert await locked.list("/dir") == ["a.txt"]
        assert await locked.exists("/dir/a.txt") is True
        assert await locked.read_range("/dir/a.txt", 0, 5) == "hello"
        assert lock.acquired == []

    async def test_on_change_bypasses_lock(self) -> None:
        inner = MemoryKnowledgeStore()
        lock = _FakeLock()
        locked = LockedKnowledgeStore(inner, lock)
        received: list[str] = []

        async def callback(path: str) -> None:
            received.append(path)

        sub = await locked.on_change("/watched", callback)
        try:
            await inner.write("/watched/file.txt", "x")
            assert received == ["/watched/file.txt"]
            assert lock.acquired == []
        finally:
            await sub.close()

    @pytest.mark.parametrize("alias", ["log/events.jsonl", "//log//events.jsonl/", "/log/events.jsonl/"])
    async def test_aliased_path_takes_the_canonical_lock(self, alias: str) -> None:
        lock = _FakeLock()
        locked = LockedKnowledgeStore(MemoryKnowledgeStore(), lock)

        await locked.write(alias, "hello")
        await locked.append(alias, " world")
        await locked.delete(alias)

        canonical = "store:write:/log/events.jsonl"
        assert lock.acquired == [(canonical, 30.0)] * 3
        assert lock.released == [canonical] * 3

    @pytest.mark.parametrize("alias", ["log/events.jsonl", "//log//events.jsonl/", "/log/events.jsonl/"])
    async def test_aliased_path_releases_the_canonical_lock_on_inner_exception(self, alias: str) -> None:
        lock = _FakeLock()
        locked = LockedKnowledgeStore(_ExplodingStore(), lock)

        with pytest.raises(ValueError, match="boom"):
            await locked.write(alias, "hello")
        assert lock.released == ["store:write:/log/events.jsonl"]
