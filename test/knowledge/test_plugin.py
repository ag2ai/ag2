# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import gc
import json
import sys
import warnings
from collections.abc import AsyncGenerator
from pathlib import Path
from uuid import uuid4
from weakref import ref

import pytest
import pytest_asyncio
from dirty_equals import AnyThing, IsPartialDataclass, IsPartialDict

from ag2 import Agent, Context, MemoryStream, observer, tool
from ag2.aggregate import AggregateTrigger
from ag2.compact import CompactTrigger, TailWindowCompact
from ag2.events import (
    BaseEvent,
    CompactionStarted,
    ModelMessage,
    ModelRequest,
    ObserverCompleted,
    TextInput,
    ToolCallEvent,
    ToolResultEvent,
    ToolResultsEvent,
)
from ag2.exceptions import HumanInputFailedError
from ag2.knowledge import (
    ChangeCallback,
    ChangeSubscription,
    DiskKnowledgeStore,
    EventLogWriter,
    KnowledgeMutationScope,
    KnowledgePlugin,
    KnowledgeStore,
    LockedKnowledgeStore,
    MemoryKnowledgeStore,
    RedisKnowledgeStore,
    SqliteKnowledgeStore,
)
from ag2.middleware import BaseMiddleware, Middleware, ToolExecution, ToolResultType, approval_required
from ag2.testing import Gate, TestConfig, TrackingConfig
from ag2.tools.schemas import ToolSchema
from ag2.tools.types import Tool
from test._helpers import ScriptedHuman


async def ask_with_temporary_store(agent: Agent) -> ref[MemoryKnowledgeStore]:
    store = MemoryKnowledgeStore()
    reference = ref(store)
    reply = await agent.ask("use temporary memory", dependencies={KnowledgeStore: store})
    assert reply.body == "done"
    assert await store.exists("/.initialized")
    return reference


@pytest.mark.asyncio
async def test_completed_invocations_release_overridden_stores() -> None:
    agent = Agent("temporary", config=TestConfig("done"), plugins=[KnowledgePlugin(MemoryKnowledgeStore())])
    references = [await ask_with_temporary_store(agent) for _ in range(10)]
    await asyncio.sleep(0)
    gc.collect()

    assert all(reference() is None for reference in references)
    reply = await agent.ask("agent still works")
    assert reply.body == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("invocation_override", [False, True])
async def test_plugin_uses_effective_store_for_tool_bootstrap_and_logging(invocation_override: bool) -> None:
    default = MemoryKnowledgeStore()
    effective = MemoryKnowledgeStore()
    config = TrackingConfig(
        TestConfig(
            ToolCallEvent(name="knowledge", arguments='{"action":"write","path":"/note","content":"hello"}'),
            "done",
        )
    )
    agent = Agent(
        "writer",
        config=config,
        plugins=[
            KnowledgePlugin(
                default,
                aggregate=RememberHistory(),
                aggregate_trigger=AggregateTrigger(on_end=True),
                compact=TailWindowCompact(1),
                compact_trigger=CompactTrigger(max_events=1),
            )
        ],
        dependencies={} if invocation_override else {KnowledgeStore: effective},
    )
    assert await effective.list("/") == []

    reply = await agent.ask("Remember hello", dependencies={KnowledgeStore: effective} if invocation_override else {})

    assert reply.body == "done"
    assert config.calls[0] == IsPartialDataclass(
        dependencies=IsPartialDict({KnowledgeStore: effective}),
        tools=(
            IsPartialDataclass(
                function=IsPartialDataclass(
                    name="knowledge",
                    parameters=IsPartialDict({
                        "properties": {"action": AnyThing, "path": AnyThing, "content": AnyThing},
                    }),
                ),
            ),
        ),
    )
    assert await effective.read("/note") == "hello"
    assert await effective.read("/remembered") == "Remember hello"
    assert await effective.read(f"/log/{reply.context.stream.id}.dropped-1.jsonl") is not None
    skill = await effective.read("/SKILL.md")
    assert skill is not None
    assert "writer" in skill
    assert await effective.read(f"/log/{reply.context.stream.id}.jsonl") is not None
    assert await default.list("/") == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "path", "error"),
    [
        ("write", "/log/{stream}.jsonl", "The /log/ directory is read-only through this tool."),
        ("write", "log//{stream}.jsonl", "The /log/ directory is read-only through this tool."),
        ("write", "/LOG/{stream}.jsonl", "The /log/ directory is read-only through this tool."),
        ("delete", "/log/{stream}.jsonl", "The /log/ directory is read-only through this tool."),
        ("delete", "/log", "The /log/ directory is read-only through this tool."),
        ("delete", "//", "The knowledge store root cannot be deleted through this tool."),
    ],
)
async def test_knowledge_tool_cannot_mutate_event_logs(
    scoped_store: KnowledgeStore, action: str, path: str, error: str
) -> None:
    store = scoped_store
    writer = EventLogWriter(store)
    archived_id = uuid4()
    await writer.persist(archived_id, [ModelMessage("archived")])
    original_log = await store.read(f"/log/{archived_id}.jsonl")
    call = ToolCallEvent(
        name="knowledge",
        arguments=json.dumps({"action": action, "path": path.format(stream=archived_id), "content": "note"}),
    )
    config = TrackingConfig(TestConfig(call, "done"))
    reply = await Agent("logger", config=config, plugins=[KnowledgePlugin(store)]).ask("Manage knowledge")

    [results] = [e for e in config.calls[-1].messages if isinstance(e, ToolResultsEvent)]
    assert results == ToolResultsEvent([ToolResultEvent.from_call(call, f"Error: {error}")])
    assert await store.read(f"/log/{archived_id}.jsonl") == original_log
    assert await writer.load(reply.context.stream.id)


def _require_disk_backend() -> None:
    if sys.platform == "win32":
        pytest.skip("DiskKnowledgeStore is POSIX-only")
    pytest.importorskip("watchdog")


@pytest_asyncio.fixture(params=["memory", "sqlite", "disk", pytest.param("redis", marks=pytest.mark.redis)])
async def scoped_store(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncGenerator[KnowledgeStore]:
    if request.param == "memory":
        yield MemoryKnowledgeStore()
    elif request.param == "sqlite":
        sqlite = SqliteKnowledgeStore(tmp_path / "knowledge.db")
        try:
            yield sqlite
        finally:
            sqlite.close()
    elif request.param == "disk":
        _require_disk_backend()
        yield DiskKnowledgeStore(tmp_path)
    else:
        socket: str = request.getfixturevalue("redis_socket")
        redis = RedisKnowledgeStore(f"unix://{socket}", key_prefix=f"knowledge-test:{uuid4()}")
        try:
            yield redis
        finally:
            await redis.close()


class NoopBootstrap:
    async def bootstrap(self, store: KnowledgeStore, actor_name: str) -> None:
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "path", "result"),
    [
        ("read", "/log/example.jsonl", "archived"),
        ("list", "/log/", "example.jsonl"),
        ("write", "/log-notes/example.md", "Written to /log-notes/example.md"),
        ("delete", "/log-notes/example.md", "Deleted: /log-notes/example.md"),
        ("delete", "/log-notes/", "Deleted: /log-notes/"),
    ],
)
async def test_knowledge_tool_still_allows_log_reads_and_other_mutations(
    scoped_store: KnowledgeStore, action: str, path: str, result: str
) -> None:
    store = scoped_store
    await store.write("/log/example.jsonl", "archived")
    await store.write("/log-notes/example.md", "original note")
    call = ToolCallEvent(name="knowledge", arguments=json.dumps({"action": action, "path": path, "content": "note"}))
    config = TrackingConfig(TestConfig(call, "done"))
    agent = Agent(
        "logger", config=config, plugins=[KnowledgePlugin(store, write_event_log=False, bootstrap=NoopBootstrap())]
    )
    await agent.ask("Manage knowledge")

    [results] = [e for e in config.calls[-1].messages if isinstance(e, ToolResultsEvent)]
    assert results == ToolResultsEvent([ToolResultEvent.from_call(call, result)])
    assert await store.read("/log/example.jsonl") == "archived"
    expected_note = {"write": "note", "delete": None}.get(action, "original note")
    assert await store.read("/log-notes/example.md") == expected_note


class InProcessLock:
    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}

    async def acquire(self, name: str, ttl: float) -> bool:
        return await self._locks.setdefault(name, asyncio.Lock()).acquire()

    async def release(self, name: str) -> None:
        self._locks[name].release()


@pytest.mark.asyncio
@pytest.mark.parametrize("locked", [False, True], ids=["disk", "locked-disk"])
@pytest.mark.parametrize(
    ("action", "path", "error"),
    [
        ("write", "/./log/example.jsonl", "Use a path without '.' or '..' segments."),
        ("delete", "/log/..", "Use a path without '.' or '..' segments."),
        ("write", "/archive/example.jsonl", "The /log/ directory is read-only through this tool."),
        ("delete", "/archive", "The /log/ directory is read-only through this tool."),
        ("write", "/linked-note", "Files with multiple hard links cannot be written through this tool."),
    ],
)
async def test_knowledge_tool_protects_disk_log_aliases(
    tmp_path: Path, locked: bool, action: str, path: str, error: str
) -> None:
    _require_disk_backend()
    store: KnowledgeStore = DiskKnowledgeStore(tmp_path)
    await store.write("/log/example.jsonl", "archived")
    (tmp_path / "archive").symlink_to(tmp_path / "log", target_is_directory=True)
    (tmp_path / "linked-note").hardlink_to(tmp_path / "log" / "example.jsonl")
    if locked:
        store = LockedKnowledgeStore(store, InProcessLock())
    call = ToolCallEvent(name="knowledge", arguments=json.dumps({"action": action, "path": path, "content": "note"}))
    config = TrackingConfig(TestConfig(call, "done"))
    await Agent("logger", config=config, plugins=[KnowledgePlugin(store, write_event_log=False)]).ask(
        "Manage knowledge"
    )

    [results] = [e for e in config.calls[-1].messages if isinstance(e, ToolResultsEvent)]
    assert results == ToolResultsEvent([ToolResultEvent.from_call(call, f"Error: {error}")])
    assert await store.read("/log/example.jsonl") == "archived"


class UnscopedKnowledgeStore:
    """An application store that implements only the base KnowledgeStore protocol."""

    def __init__(self) -> None:
        self._backing = MemoryKnowledgeStore()

    async def read(self, path: str) -> str | None:
        return await self._backing.read(path)

    async def write(self, path: str, content: str) -> None:
        await self._backing.write(path, content)

    async def list(self, path: str = "/") -> list[str]:
        return await self._backing.list(path)

    async def delete(self, path: str) -> None:
        await self._backing.delete(path)

    async def exists(self, path: str) -> bool:
        return await self._backing.exists(path)

    async def append(self, path: str, content: str) -> int:
        return await self._backing.append(path, content)

    async def read_range(self, path: str, start: int, end: int | None = None) -> str:
        return await self._backing.read_range(path, start, end)

    async def on_change(self, path: str, callback: ChangeCallback) -> ChangeSubscription:
        return await self._backing.on_change(path, callback)


class WriteOnceMemoryStore(MemoryKnowledgeStore):
    async def write(self, path: str, content: str) -> None:
        if await self.exists(path):
            raise PermissionError("Existing notes are read-only.")
        await super().write(path, content)


class NoDeleteDiskStore(DiskKnowledgeStore):
    async def delete(self, path: str) -> None:
        raise PermissionError("This application does not delete files.")


class PartiallyScopedMemoryStore(WriteOnceMemoryStore):
    async def delete_scoped(self, path: str, *, scope: KnowledgeMutationScope) -> None:
        await self.delete(scope.check_path(path, recursive=True))


class ScopedWriteOnceMemoryStore(WriteOnceMemoryStore):
    async def write_scoped(self, path: str, content: str, *, scope: KnowledgeMutationScope) -> None:
        await self.write(scope.check_path(path), content)

    async def delete(self, path: str) -> None:
        raise PermissionError("Deletion requires a scope.")

    async def delete_scoped(self, path: str, *, scope: KnowledgeMutationScope) -> None:
        await super().delete(scope.check_path(path, recursive=True))


class NonCallableScopedStore(UnscopedKnowledgeStore):
    write_scoped = False
    delete_scoped = False


@pytest.fixture(params=["custom", "memory-subclass", "disk-subclass", "partial-opt-in", "non-callable-opt-in"])
def custom_store(request: pytest.FixtureRequest, tmp_path: Path) -> KnowledgeStore:
    if request.param == "memory-subclass":
        return WriteOnceMemoryStore()
    if request.param == "partial-opt-in":
        return PartiallyScopedMemoryStore()
    if request.param == "non-callable-opt-in":
        return NonCallableScopedStore()
    if request.param == "disk-subclass":
        _require_disk_backend()
        return NoDeleteDiskStore(tmp_path)
    return UnscopedKnowledgeStore()


@pytest.mark.asyncio
@pytest.mark.parametrize("locked", [False, True], ids=["unwrapped", "locked"])
async def test_knowledge_tool_is_read_only_without_explicit_scoped_mutations(
    custom_store: KnowledgeStore, locked: bool
) -> None:
    store: KnowledgeStore = LockedKnowledgeStore(custom_store, InProcessLock()) if locked else custom_store
    await store.write("/notes/shared.md", "original")
    read = ToolCallEvent(name="knowledge", arguments='{"action":"read","path":"/notes/shared.md"}')
    listing = ToolCallEvent(name="knowledge", arguments='{"action":"list","path":"/notes/"}')
    write = ToolCallEvent(name="knowledge", arguments='{"action":"write","path":"/notes/shared.md","content":"new"}')
    delete = ToolCallEvent(name="knowledge", arguments='{"action":"delete","path":"/notes/shared.md"}')
    config = TrackingConfig(TestConfig(read, listing, write, delete, "done"))
    reply = await Agent("logger", config=config, plugins=[KnowledgePlugin(store)]).ask("Manage knowledge")

    results = [e for e in config.calls[-1].messages if isinstance(e, ToolResultsEvent)]
    denial = "Error: This knowledge store does not support writes or deletes through this tool."
    assert results == [
        ToolResultsEvent([ToolResultEvent.from_call(read, "original")]),
        ToolResultsEvent([ToolResultEvent.from_call(listing, "shared.md")]),
        ToolResultsEvent([ToolResultEvent.from_call(write, denial)]),
        ToolResultsEvent([ToolResultEvent.from_call(delete, denial)]),
    ]
    assert await store.read("/notes/shared.md") == "original"
    assert await EventLogWriter(store).load(reply.context.stream.id)


@pytest.mark.asyncio
@pytest.mark.parametrize("locked", [False, True], ids=["unwrapped", "locked"])
async def test_knowledge_tool_respects_custom_scoped_mutations(locked: bool) -> None:
    custom = ScopedWriteOnceMemoryStore()
    store: KnowledgeStore = LockedKnowledgeStore(custom, InProcessLock()) if locked else custom
    await store.write("/notes/shared.md", "original")
    await store.write("/drafts/old.md", "stale")
    replace = ToolCallEvent(name="knowledge", arguments='{"action":"write","path":"/notes/shared.md","content":"new"}')
    create = ToolCallEvent(name="knowledge", arguments='{"action":"write","path":"/notes/new.md","content":"new"}')
    delete = ToolCallEvent(name="knowledge", arguments='{"action":"delete","path":"/drafts/"}')
    config = TrackingConfig(TestConfig(replace, create, delete, "done"))
    await Agent("logger", config=config, plugins=[KnowledgePlugin(store)]).ask("Manage knowledge")

    assert [e for e in config.calls[-1].messages if isinstance(e, ToolResultsEvent)] == [
        ToolResultsEvent([ToolResultEvent.from_call(replace, "Error: Existing notes are read-only.")]),
        ToolResultsEvent([ToolResultEvent.from_call(create, "Written to /notes/new.md")]),
        ToolResultsEvent([ToolResultEvent.from_call(delete, "Deleted: /drafts/")]),
    ]
    assert await store.read("/notes/shared.md") == "original"
    assert await store.read("/notes/new.md") == "new"
    assert await store.read("/drafts/old.md") is None


class RememberHistory:
    async def aggregate(self, events: list[BaseEvent], context: Context, store: KnowledgeStore) -> None:
        texts = [
            part.content
            for event in events
            if isinstance(event, ModelRequest)
            for part in event.parts
            if isinstance(part, TextInput)
        ]
        await store.write("/remembered", "|".join(texts))


@observer(ObserverCompleted)
async def completion_note(event: ObserverCompleted, ctx: Context) -> None:
    await ctx.send(ModelMessage("observer finished"))


@pytest.mark.asyncio
async def test_aggregation_sees_history_before_compaction_and_log_includes_observer_completion() -> None:
    store = MemoryKnowledgeStore()
    agent = Agent(
        "maintainer",
        config=TestConfig("done"),
        plugins=[
            KnowledgePlugin(
                store,
                aggregate=RememberHistory(),
                aggregate_trigger=AggregateTrigger(on_end=True),
                compact=TailWindowCompact(target=1),
                compact_trigger=CompactTrigger(max_events=1),
            )
        ],
        observers=[completion_note],
    )
    reply = await agent.ask("remember this", stream=MemoryStream(persist_all=True))

    assert await store.read("/remembered") == "remember this"
    history = await reply.context.stream.history.get_events()
    assert not any(isinstance(e, ModelRequest) and e.parts == [TextInput("remember this")] for e in history)
    log = await EventLogWriter(store).load(reply.context.stream.id)
    assert any(record.type_name == "ag2.events.lifecycle.ObserverCompleted" for record in log)
    assert any(
        record.type_name == "ag2.events.types.ModelMessage" and record.data["content"] == "observer finished"
        for record in log
    )


async def write_during_prompt(ctx: Context) -> str:
    await ctx.dependencies[KnowledgeStore].write("/before-rejection", "unexpected")
    return "prompt"


@pytest.mark.asyncio
@pytest.mark.parametrize("invocation_prompt", [False, True])
async def test_second_plugin_rejected_before_dynamic_prompts(invocation_prompt: bool) -> None:
    first = MemoryKnowledgeStore()
    second = MemoryKnowledgeStore()
    plugin = KnowledgePlugin(second)
    agent = Agent("doubled", config=TestConfig("unreachable"), plugins=[KnowledgePlugin(first)])
    (plugin if invocation_prompt else agent).prompt(write_during_prompt)
    with pytest.raises(ValueError, match="Only one KnowledgePlugin"):
        await agent.ask("hello", plugins=[plugin])
    assert await first.list("/") == []
    assert await second.list("/") == []


@pytest.mark.asyncio
@pytest.mark.filterwarnings("error::DeprecationWarning")
async def test_agent_without_knowledge_gets_no_store_or_tool() -> None:
    config = TrackingConfig(TestConfig("ok"))
    agent = Agent("bare", config=config)

    await agent.ask("hi")

    [call] = config.calls
    assert call == IsPartialDataclass(tools=())
    assert KnowledgeStore not in call.dependencies


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["ask", "run", "reply.ask", "reply.run"])
async def test_invocation_plugin_is_scoped_to_its_turn(entry: str) -> None:
    store = MemoryKnowledgeStore()
    config = TrackingConfig(TestConfig("first", "second", "third"))
    agent = Agent("caller", config=config)
    plugin = KnowledgePlugin(store)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        if entry.startswith("reply"):
            previous = await agent.ask("start")
            if entry == "reply.ask":
                reply = await previous.ask("with knowledge", plugins=[plugin])
            else:
                async with previous.run("with knowledge", plugins=[plugin]) as run:
                    reply = await run.result()
        elif entry == "run":
            async with agent.run("with knowledge", plugins=[plugin]) as run:
                run.start()
                reply = await run.result()
        else:
            reply = await agent.ask("with knowledge", plugins=[plugin])
    assert config.calls[-1] == IsPartialDataclass(
        dependencies=IsPartialDict({KnowledgeStore: store}),
        tools=(IsPartialDataclass(function=IsPartialDataclass(name="knowledge")),),
    )
    context = reply.context
    assert KnowledgeStore not in context.dependencies
    log_before = await store.read(f"/log/{reply.context.stream.id}.jsonl")
    await reply.ask("without knowledge")
    last_call = config.calls[-1]
    assert last_call == IsPartialDataclass(tools=())
    assert KnowledgeStore not in last_call.dependencies
    assert await store.read(f"/log/{reply.context.stream.id}.jsonl") == log_before
    assert agent.tools == []


class SlowBootstrap:
    def __init__(self) -> None:
        self.calls = 0
        self.gate = Gate()

    async def bootstrap(self, store: KnowledgeStore, actor_name: str) -> None:
        self.calls += 1
        await self.gate.pause()
        await store.write("/custom", actor_name)


class ReadInitialized(Tool):
    name = "initialized"

    async def schemas(self, context: Context) -> list[ToolSchema]:
        store = context.dependencies[KnowledgeStore]
        assert await store.read("/custom") == "booter"
        return []


@pytest.mark.asyncio
@pytest.mark.parametrize("override", [False, True])
async def test_concurrent_calls_wait_for_custom_bootstrap_before_schema_resolution(override: bool) -> None:
    bootstrap = SlowBootstrap()
    configured = MemoryKnowledgeStore()
    store = MemoryKnowledgeStore() if override else configured
    dependencies = {KnowledgeStore: store}
    agent = Agent(
        "booter",
        config=TestConfig("ok"),
        tools=[ReadInitialized()],
        plugins=[KnowledgePlugin(configured, bootstrap=bootstrap)],
    )
    assert await store.list("/") == []
    async with asyncio.TaskGroup() as tasks:
        first = tasks.create_task(agent.ask("first", stream=MemoryStream(), dependencies=dependencies))
        await bootstrap.gate.wait_until_running()
        second = tasks.create_task(agent.ask("second", stream=MemoryStream(), dependencies=dependencies))
        await asyncio.sleep(0)  # Let the second ask contend for the store before bootstrap finishes.
        assert not first.done() and not second.done()
        bootstrap.gate.release()
    await agent.ask("third", dependencies=dependencies)
    assert bootstrap.calls == 1


class FailingBootstrap:
    """Fails on the first call, succeeds afterwards."""

    def __init__(self) -> None:
        self.calls = 0

    async def bootstrap(self, store: KnowledgeStore, actor_name: str) -> None:
        self.calls += 1
        if self.calls == 1:
            await store.write("/partial", "half-initialized")
            raise RuntimeError("bootstrap failed midway")
        await store.write("/custom", actor_name)


@pytest.mark.asyncio
async def test_failed_bootstrap_does_not_leave_initialized_sentinel() -> None:
    """A bootstrap that fails midway must not leave the store marked
    initialized: the next run must bootstrap again instead of running
    forever on a half-initialized store."""
    bootstrap = FailingBootstrap()
    store = MemoryKnowledgeStore()
    agent = Agent(
        "booter",
        config=TestConfig("done"),
        plugins=[KnowledgePlugin(store, bootstrap=bootstrap)],
    )

    with pytest.raises(RuntimeError, match="bootstrap failed midway"):
        await agent.ask("first")

    assert not await store.exists("/.initialized")
    assert await store.read("/partial") == "half-initialized"

    await agent.ask("second")

    assert bootstrap.calls == 2
    assert await store.exists("/.initialized")
    assert await store.read("/custom") == "booter"


class ApproveKnowledge(BaseMiddleware):
    async def on_tool_execution(
        self, call_next: ToolExecution, event: ToolCallEvent, context: Context
    ) -> ToolResultType:
        return await approval_required()(call_next, event, context)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["write", "delete"])
@pytest.mark.parametrize("answer", ["yes", "no"])
async def test_tool_approval_controls_action_and_maintenance_still_runs(action: str, answer: str) -> None:
    store = MemoryKnowledgeStore()
    await store.write("/target", "old")
    agent = Agent(
        "approved",
        config=TestConfig(
            ToolCallEvent(
                name="knowledge", arguments=json.dumps({"action": action, "path": "/target", "content": "new"})
            ),
            "done",
        ),
        plugins=[KnowledgePlugin(store, aggregate=RememberHistory(), aggregate_trigger=AggregateTrigger(on_end=True))],
        middleware=[Middleware(ApproveKnowledge)],
        hitl_hook=ScriptedHuman(answer),
    )
    reply = await agent.ask("maintain memory")
    expected = ("new" if action == "write" else None) if answer == "yes" else "old"
    assert await store.read("/target") == expected
    assert await store.read("/remembered") == "maintain memory"
    assert await store.exists("/.initialized")
    assert await store.read(f"/log/{reply.context.stream.id}.jsonl") is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError("model failed"), asyncio.CancelledError()])
async def test_failure_and_cancellation_aggregate_without_compaction_or_final_log(failure: BaseException) -> None:
    store = MemoryKnowledgeStore()
    stream = MemoryStream(persist_all=True)
    agent = Agent(
        "failing",
        config=TestConfig("initial", failure),
    )
    previous = await agent.ask("initial", stream=stream)
    plugin = KnowledgePlugin(
        store,
        aggregate=RememberHistory(),
        aggregate_trigger=AggregateTrigger(on_end=True),
        compact=TailWindowCompact(1),
        compact_trigger=CompactTrigger(max_events=1),
    )
    with pytest.raises(type(failure)):
        await previous.ask("remember failed attempt", plugins=[plugin], observers=[completion_note])
    assert await store.read("/remembered") == "initial|remember failed attempt"
    assert await store.read(f"/log/{stream.id}.jsonl") is None
    assert any(isinstance(e, ObserverCompleted) for e in await stream.history.get_events())
    assert not any(isinstance(e, CompactionStarted) for e in await stream.history.get_events())


@pytest.mark.asyncio
async def test_invocation_tool_overrides_plugin_knowledge_once() -> None:
    store = MemoryKnowledgeStore()
    override = tool(replace_knowledge, name="knowledge")
    call = ToolCallEvent(name="knowledge", arguments="{}")
    config = TrackingConfig(TestConfig(call, "done"))
    reply = await Agent("override", config=config, plugins=[KnowledgePlugin(store)]).ask(
        "use override", tools=[override]
    )
    [results] = [e for e in config.calls[-1].messages if isinstance(e, ToolResultsEvent)]
    assert reply.body == "done"
    assert results == ToolResultsEvent([ToolResultEvent.from_call(call, "override")])
    assert config.calls[0] == IsPartialDataclass(
        tools=(IsPartialDataclass(function=IsPartialDataclass(name="knowledge")),),
    )


def replace_knowledge() -> str:
    return "override"


@pytest.mark.asyncio
async def test_parent_plugin_does_not_equip_explicit_worker() -> None:
    worker_config = TrackingConfig(TestConfig("worker done"))
    worker = Agent("worker", config=worker_config)
    root = Agent(
        "root",
        config=TestConfig(ToolCallEvent(name="task_worker", arguments='{"objective":"work"}'), "done"),
        plugins=[KnowledgePlugin(MemoryKnowledgeStore())],
        tools=[worker.as_tool(description="Work")],
    )
    await root.ask("delegate")
    assert worker_config.calls[0] == IsPartialDataclass(tools=())


@pytest.mark.asyncio
async def test_failed_run_still_writes_event_log() -> None:
    store = MemoryKnowledgeStore()
    stream = MemoryStream()
    agent = Agent("failing", config=TestConfig(RuntimeError("failed")), plugins=[KnowledgePlugin(store)])

    with pytest.raises(RuntimeError, match="failed"):
        async with agent.run("failed attempt", stream=stream) as run:
            await run.result()

    assert await store.read(f"/log/{stream.id}.jsonl") is not None


async def broken_approval(request: object) -> str:
    raise OSError("approval channel unavailable")


async def cancelled_approval(request: object) -> str:
    raise asyncio.CancelledError


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_approval_channel_failure_preserves_continuation_cleanup(cancel: bool) -> None:
    store = MemoryKnowledgeStore()
    stream = MemoryStream()
    agent = Agent(
        "approval",
        config=TestConfig(
            "initial",
            ToolCallEvent(
                name="knowledge",
                arguments='{"action":"write","path":"/target","content":"new"}',
            ),
        ),
    )
    previous = await agent.ask("initial", stream=stream)
    plugin = KnowledgePlugin(store, aggregate=RememberHistory(), aggregate_trigger=AggregateTrigger(on_end=True))
    with pytest.raises(asyncio.CancelledError if cancel else HumanInputFailedError):
        await previous.ask(
            "remember attempt",
            plugins=[plugin],
            middleware=[Middleware(ApproveKnowledge)],
            hitl_hook=cancelled_approval if cancel else broken_approval,
        )
    assert await store.read("/target") is None
    assert await store.read("/remembered") == "initial|remember attempt"
    assert await store.read(f"/log/{stream.id}.jsonl") is None


class BrokenBootstrap:
    async def bootstrap(self, store: KnowledgeStore, actor_name: str) -> None:
        raise OSError("bootstrap failed")


@pytest.mark.asyncio
async def test_bootstrap_failure_propagates_before_model_execution() -> None:
    store = MemoryKnowledgeStore()
    config = TrackingConfig(TestConfig("unreachable"))
    agent = Agent("broken", config=config, plugins=[KnowledgePlugin(store, bootstrap=BrokenBootstrap())])
    with pytest.raises(OSError, match="bootstrap failed"):
        await agent.ask("start")
    assert config.calls == []
    assert await store.list("/log") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("invocation", [False, True])
async def test_second_plugin_rejected_before_store_io(invocation: bool) -> None:
    first = MemoryKnowledgeStore()
    second = MemoryKnowledgeStore()
    with pytest.raises(ValueError, match="Only one KnowledgePlugin"):
        agent = Agent(
            "doubled",
            config=TestConfig("unreachable"),
            plugins=[KnowledgePlugin(first)] if invocation else [KnowledgePlugin(first), KnowledgePlugin(second)],
        )
        await agent.ask("hello", plugins=[KnowledgePlugin(second)])
    assert await first.list("/") == []
    assert await second.list("/") == []


def test_compact_without_a_trigger_is_rejected() -> None:
    with pytest.raises(ValueError, match="requires compact_trigger"):
        KnowledgePlugin(MemoryKnowledgeStore(), compact=TailWindowCompact(1))


def test_aggregate_trigger_without_a_strategy_is_rejected() -> None:
    with pytest.raises(ValueError, match="requires an aggregate strategy"):
        KnowledgePlugin(MemoryKnowledgeStore(), aggregate_trigger=AggregateTrigger(on_end=True))


@pytest.mark.asyncio
async def test_worker_plugin_store_wins_over_inherited_parent_store() -> None:
    parent_store = MemoryKnowledgeStore()
    worker_store = MemoryKnowledgeStore()
    worker = Agent(
        "worker",
        config=TestConfig(
            ToolCallEvent(name="knowledge", arguments='{"action":"write","path":"/note","content":"worker"}'),
            "worker done",
        ),
        plugins=[KnowledgePlugin(worker_store)],
    )
    parent = Agent(
        "parent",
        config=TestConfig(ToolCallEvent(name="task_worker", arguments='{"objective":"work"}'), "done"),
        plugins=[KnowledgePlugin(parent_store)],
        tools=[worker.as_tool(description="Work")],
    )

    await parent.ask("delegate")

    assert await worker_store.read("/note") == "worker"
    skill = await worker_store.read("/SKILL.md")
    assert skill is not None
    assert "worker" in skill
    assert await parent_store.read("/note") is None


@pytest.mark.asyncio
async def test_request_store_overrides_worker_plugin_store() -> None:
    tenant_store = MemoryKnowledgeStore()
    shared_store = MemoryKnowledgeStore()
    worker = Agent(
        "worker",
        config=TestConfig(
            ToolCallEvent(name="knowledge", arguments='{"action":"write","path":"/note","content":"tenant"}'),
            "worker done",
        ),
        plugins=[KnowledgePlugin(shared_store)],
    )
    parent = Agent(
        "parent",
        config=TestConfig(ToolCallEvent(name="task_worker", arguments='{"objective":"work"}'), "done"),
        plugins=[KnowledgePlugin(MemoryKnowledgeStore())],
        tools=[worker.as_tool(description="Work")],
    )

    await parent.ask("delegate", dependencies={KnowledgeStore: tenant_store})

    assert await tenant_store.read("/note") == "tenant"
    assert await shared_store.read("/note") is None
