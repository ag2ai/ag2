# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from uuid import uuid4

import pytest
from mcp.server.context import ServerRequestContext
from mcp.types import CallToolResult
from starlette.requests import Request

from ag2 import Agent
from ag2.context import ConversationContext
from ag2.events import ModelRequest, TextInput
from ag2.mcp import MCPServer
from ag2.mcp.errors import UnknownConversationError
from ag2.mcp.executor import AgentExecutor
from ag2.mcp.sessions import SessionConfig, SessionStore
from ag2.mcp.testing import connect
from ag2.testing import TestConfig

from ._helpers import Clock, RecordingConfig, greeter, handle_of, request_context


def _http_context(session_id: str | None) -> ServerRequestContext[None, Request]:
    headers = [(b"mcp-session-id", session_id.encode())] if session_id is not None else []
    return request_context(Request({"type": "http", "headers": headers}))


@pytest.mark.asyncio
class TestMultiTurnHistory:
    async def test_same_session_accumulates_history(self) -> None:
        config = RecordingConfig(TestConfig("ok"))
        executor = AgentExecutor(Agent("a", config=config), stream_progress=False, session_store=SessionStore())
        await executor.call("ask", message="first", request_context=_http_context("sess-1"))
        await executor.call("ask", message="second", request_context=_http_context("sess-1"))

        assert config.prompts == [["first"], ["first", "second"]]
        first, second = config.calls
        assert len(second.messages) > len(first.messages)

    @pytest.mark.parametrize(
        ("first_id", "second_id", "sessions", "stateless_http"),
        [
            pytest.param("a", "b", True, False, id="different-sessions"),
            pytest.param("a", "a", False, False, id="sessions-disabled"),
            pytest.param(None, None, True, False, id="missing-header"),
            pytest.param(None, None, True, True, id="stateless-http"),
            pytest.param("a", "a", True, True, id="stateless-ignores-client-supplied-id"),
        ],
    )
    async def test_http_turns_start_fresh_without_a_shared_session(
        self, first_id: str | None, second_id: str | None, sessions: bool, stateless_http: bool
    ) -> None:
        config = RecordingConfig(TestConfig("ok"))
        executor = AgentExecutor(
            Agent("a", config=config),
            stream_progress=False,
            session_store=SessionStore() if sessions else None,
            stateless_http=stateless_http,
        )

        await executor.call("ask", message="first", request_context=_http_context(first_id))
        await executor.call("ask", message="second", request_context=_http_context(second_id))

        assert config.prompts == [["first"], ["second"]]
        first, second = config.calls
        assert len(second.messages) == len(first.messages)


@pytest.mark.asyncio
class TestSessionStore:
    async def test_same_session_reuses_stream_id(self) -> None:
        store = SessionStore()

        first = await store.acquire("s")
        second = await store.acquire("s")

        assert first.id == second.id

    async def test_distinct_sessions_get_distinct_streams(self) -> None:
        store = SessionStore()

        assert (await store.acquire("a")).id != (await store.acquire("b")).id

    @pytest.mark.parametrize("principal", ["another-principal", None])
    async def test_only_the_owner_can_reuse_a_session(self, principal: str | None) -> None:
        store = SessionStore()
        original = await store.acquire("owned-session", principal="owner")

        with pytest.raises(UnknownConversationError):
            await store.acquire("owned-session", principal=principal)
        with pytest.raises(UnknownConversationError):
            async with store.session("owned-session", principal=principal):
                pass

        async with store.session("owned-session", principal="owner") as conversation:
            assert conversation.stream.id == original.id

    async def test_lru_eviction_resets_history(self) -> None:
        store = SessionStore(max_sessions=1)

        original = (await store.acquire("a")).id
        await store.acquire("b")  # evicts "a"
        revived = (await store.acquire("a")).id

        # "a" was evicted, so it comes back with a fresh (empty) stream id.
        assert revived != original

    async def test_ttl_expiry_resets_history(self) -> None:
        clock = Clock()
        store = SessionStore(ttl=10.0, clock=clock)

        original = (await store.acquire("a")).id
        clock.advance(20.0)
        revived = (await store.acquire("a")).id

        assert revived != original

    async def test_session_serializes_concurrent_turns(self) -> None:
        store = SessionStore()
        attempted = asyncio.Event()
        entered = asyncio.Event()

        async def second_turn() -> None:
            attempted.set()
            async with store.session("s"):
                entered.set()

        async with asyncio.timeout(5), asyncio.TaskGroup() as tasks, store.session("s"):
            tasks.create_task(second_turn())
            await attempted.wait()
            assert not entered.is_set()

        assert entered.is_set()

    async def test_ttl_kept_within_window(self) -> None:
        clock = Clock()
        store = SessionStore(ttl=10.0, clock=clock)

        original = (await store.acquire("a")).id
        clock.advance(5.0)
        assert (await store.acquire("a")).id == original


@pytest.mark.asyncio
class TestHandleNamedConversations:
    """A handle is just another key, so the registry's guarantees carry over."""

    async def test_fresh_mints_a_handle_that_resolves_to_the_same_stream(self) -> None:
        store = SessionStore()

        async with store.fresh() as minted:
            assert minted.handle is not None
            handle = minted.handle
            stream_id = minted.stream.id

        async with store.by_handle(handle) as continued:
            assert continued.stream.id == stream_id

    async def test_two_fresh_conversations_are_isolated(self) -> None:
        store = SessionStore()

        async with store.fresh() as one, store.fresh() as two:
            assert one.handle != two.handle
            assert one.stream.id != two.stream.id

    async def test_a_handle_the_store_never_minted_is_rejected(self) -> None:
        store = SessionStore()

        with pytest.raises(UnknownConversationError):
            async with store.by_handle(str(uuid4())):
                pass

    async def test_a_session_named_conversation_also_has_a_handle(self) -> None:
        store = SessionStore()

        async with store.session("sess-1") as named:
            assert named.handle is not None
            handle, stream_id = named.handle, named.stream.id

        # The handle names the same conversation the MCP session does, so a
        # handshake-era caller can migrate to explicit handles without losing it.
        async with store.by_handle(handle) as continued:
            assert continued.stream.id == stream_id

    async def test_idle_expiry_drops_a_handle_named_conversation(self) -> None:
        clock = Clock()
        store = SessionStore(ttl=10.0, clock=clock)

        async with store.fresh() as minted:
            handle = minted.handle
        assert handle is not None
        clock.advance(20.0)

        with pytest.raises(UnknownConversationError):
            async with store.by_handle(handle):
                pass

    async def test_lru_overflow_drops_a_handle_named_conversation(self) -> None:
        store = SessionStore(max_sessions=1)

        async with store.fresh() as first:
            handle = first.handle
        assert handle is not None
        async with store.fresh():  # evicts the first
            pass

        with pytest.raises(UnknownConversationError):
            async with store.by_handle(handle):
                pass

    async def test_a_conversation_is_bound_to_the_principal_that_created_it(self) -> None:
        store = SessionStore()

        async with store.fresh(principal="alice") as minted:
            handle = minted.handle
        assert handle is not None

        async with store.by_handle(handle, principal="alice") as continued:
            assert continued.handle == handle
        with pytest.raises(UnknownConversationError):
            async with store.by_handle(handle, principal="bob"):
                pass

    async def test_acquire_records_the_principal_of_the_handle_it_mints(self) -> None:
        """A conversation first created through ``acquire`` is reachable by its creator."""
        store = SessionStore()

        await store.acquire("s", principal="alice")
        async with store.session("s", principal="alice") as conversation:
            handle = conversation.handle
        assert handle is not None

        async with store.by_handle(handle, principal="alice") as continued:
            assert continued.handle == handle
        with pytest.raises(UnknownConversationError):
            async with store.by_handle(handle, principal="bob"):
                pass


def test_session_store_rejects_bad_config() -> None:
    with pytest.raises(ValueError):
        SessionStore(max_sessions=0)
    with pytest.raises(ValueError):
        SessionStore(ttl=0.0)


@pytest.mark.asyncio
class TestSessionId:
    async def test_http_uses_the_session_named_by_the_header(self) -> None:
        store = SessionStore()
        executor = AgentExecutor(greeter(), stream_progress=False, session_store=store)

        result = await executor.call("ask", message="hello", request_context=_http_context("abc"))

        assert isinstance(result, CallToolResult)
        async with store.session("abc") as session:
            assert handle_of(result) == session.handle

    @pytest.mark.parametrize("stateless_http", [False, True])
    async def test_stdio_reuses_the_process_conversation_across_connections(self, stateless_http: bool) -> None:
        server = MCPServer(greeter(), stateless=stateless_http)
        async with connect(server) as session:
            first = await session.call_tool("ask", {"message": "first"})
        async with connect(server) as session:
            second = await session.call_tool("ask", {"message": "second"})

        assert handle_of(first) == handle_of(second)


def test_session_config_defaults() -> None:
    cfg = SessionConfig()

    assert cfg.max_sessions == 1024
    assert cfg.ttl is None
    assert cfg.storage is None


@pytest.mark.asyncio
class TestEvictionSparesTurnsInFlight:
    """A turn holds its conversation for its whole scope, so neither bound may drop it midway."""

    @pytest.mark.parametrize("expire", [False, True], ids=["overflow", "ttl"])
    async def test_eviction_spares_the_turn_handoff(self, expire: bool) -> None:
        clock = Clock()
        store = SessionStore(max_sessions=2 if expire else 1, ttl=10.0, clock=clock)
        request = ModelRequest([TextInput("first turn")])
        queued = asyncio.Event()

        async def next_turn(handle: str) -> None:
            queued.set()
            async with store.by_handle(handle) as turn:
                assert list(await turn.stream.history.get_events()) == [request]

        async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
            async with store.session("a") as first:
                handle = first.handle
                assert handle is not None
                await first.stream.send(request, ConversationContext(stream=first.stream))
                tasks.create_task(next_turn(handle))
                await queued.wait()

            # The lock has woken the next turn, but it has not run yet.
            if expire:
                clock.advance(20.0)
            async with store.fresh():
                pass

        async with store.by_handle(handle) as continued:
            assert continued.stream.id == first.stream.id

    async def test_cancelled_queued_turn_does_not_prevent_eviction(self) -> None:
        store = SessionStore(max_sessions=1)
        queued = asyncio.Event()

        async def next_turn() -> None:
            queued.set()
            async with store.session("a"):
                pytest.fail("cancelled turn entered")

        async with asyncio.timeout(5), store.session("a") as first:
            pending = asyncio.create_task(next_turn())
            await queued.wait()
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending

        async with store.fresh():
            pass
        assert first.handle is not None
        with pytest.raises(UnknownConversationError):
            async with store.by_handle(first.handle):
                pass

    async def test_idle_expiry_keeps_the_history_of_a_turn_slower_than_the_ttl(self) -> None:
        clock = Clock()
        store = SessionStore(ttl=10.0, clock=clock)
        request = ModelRequest([TextInput("hello")])

        async with store.session("a") as held:
            await held.stream.send(request, ConversationContext(stream=held.stream))
            clock.advance(20.0)
            async with store.fresh():  # another caller's request runs maintenance
                pass

            assert list(await held.stream.history.get_events()) == [request]

    async def test_a_turn_that_outlived_the_ttl_can_be_continued(self) -> None:
        clock = Clock()
        store = SessionStore(ttl=10.0, clock=clock)

        async with store.session("a") as held:
            handle, stream_id = held.handle, held.stream.id
            clock.advance(20.0)
        assert handle is not None
        clock.advance(1.0)

        # The turn is what used the conversation, so its end restarts the idle window.
        async with store.by_handle(handle) as continued:
            assert continued.stream.id == stream_id

    async def test_overflow_drops_the_oldest_idle_conversation(self) -> None:
        store = SessionStore(max_sessions=2)

        async with store.session("a") as held:
            handle, stream_id = held.handle, held.stream.id
            async with store.fresh() as idle:
                idle_handle = idle.handle
            async with store.fresh():  # over the bound: "a" is older, but mid-turn
                pass
        assert handle is not None
        assert idle_handle is not None

        async with store.by_handle(handle) as continued:
            assert continued.stream.id == stream_id
        with pytest.raises(UnknownConversationError):
            async with store.by_handle(idle_handle):
                pass

    async def test_overflow_never_drops_the_conversation_it_is_serving(self) -> None:
        store = SessionStore(max_sessions=1)

        async with store.session("a"), store.fresh() as minted:
            handle, stream_id = minted.handle, minted.stream.id
        assert handle is not None

        # With every other conversation mid-turn the bound gives way until one ends.
        async with store.by_handle(handle) as continued:
            assert continued.stream.id == stream_id

    async def test_idle_expiry_keeps_the_history_of_a_resumed_run(self) -> None:
        clock = Clock()
        store = SessionStore(ttl=10.0, clock=clock)
        request = ModelRequest([TextInput("hello")])
        async with store.fresh() as paused:
            handle, stream = paused.handle, paused.stream
            await stream.send(request, ConversationContext(stream=stream))
        assert handle is not None

        # A resumed run works without the turn lock, which it released when it paused.
        async with store.resumed(handle):
            clock.advance(20.0)
            async with store.fresh():
                pass

            assert list(await stream.history.get_events()) == [request]

    async def test_a_resumed_run_that_outlived_the_ttl_can_be_continued(self) -> None:
        clock = Clock()
        store = SessionStore(ttl=10.0, clock=clock)
        async with store.fresh() as paused:
            handle, stream_id = paused.handle, paused.stream.id
        assert handle is not None

        async with store.resumed(handle):
            clock.advance(20.0)
        clock.advance(1.0)

        async with store.by_handle(handle) as continued:
            assert continued.stream.id == stream_id

    async def test_overflow_spares_a_resumed_run(self) -> None:
        store = SessionStore(max_sessions=1)
        async with store.fresh() as paused:
            handle, stream_id = paused.handle, paused.stream.id
        assert handle is not None

        async with store.resumed(handle), store.fresh():
            pass

        async with store.by_handle(handle) as continued:
            assert continued.stream.id == stream_id

    async def test_resuming_an_evicted_conversation_is_refused(self) -> None:
        clock = Clock()
        store = SessionStore(ttl=10.0, clock=clock)
        async with store.fresh() as paused:
            handle = paused.handle
        assert handle is not None
        clock.advance(20.0)
        async with store.fresh():  # sweeps the paused conversation
            pass

        with pytest.raises(UnknownConversationError):
            async with store.resumed(handle):
                pass
