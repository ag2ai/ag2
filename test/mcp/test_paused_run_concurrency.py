# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""What else may happen to a conversation, and to a process, while a run is paused.

A modern-era pause lets go of the conversation's turn lock, so the retry that
resumes it is not blocked by the run it is resuming. One class each: another
call naming that conversation, a round that dies between the registry and the
client, and the process going down with runs still held.
"""

import asyncio

import pytest
from mcp import ClientSession
from mcp.types import CallToolResult, InputRequiredResult
from mcp_types.version import LATEST_MODERN_VERSION
from starlette.types import Message

from ag2.mcp import MCPServer
from ag2.mcp.executor import AgentExecutor
from ag2.mcp.pause import PausedRuns, SuspendedTurn
from ag2.mcp.sessions import SessionStore
from ag2.mcp.testing import connect_modern
from ag2.stream import MemoryStream
from ag2.testing import Gate

from ._helpers import (
    Asked,
    Clock,
    accepting,
    answer,
    ask,
    asking_agent,
    declares_elicitation,
    first_text,
    handle_of,
    held_turn,
    request_context,
    retry_arguments,
)

# Only ever reached on a regression, and then it is the difference between a
# failing test and a suite that never returns.
NEVER_ON_A_PASSING_RUN = 5.0


async def _paused_conversation(session: ClientSession) -> tuple[str, InputRequiredResult]:
    opened = await ask(session)
    assert isinstance(opened, InputRequiredResult)
    completed = await answer(session, opened, accepting("blue"))
    assert isinstance(completed, CallToolResult)
    handle = handle_of(completed)
    paused = await ask(session, "again", conversation=handle)
    assert isinstance(paused, InputRequiredResult)
    return handle, paused


@pytest.mark.asyncio
class TestAConversationHoldingAPausedRun:
    """A second call naming it must be refused, and refused *promptly*.

    The paused run is still inside ``Agent.ask`` holding the lock keyed on the
    conversation's stream id, so letting the second through would park it with no
    timeout rather than interleave two turns.
    """

    async def test_a_second_call_on_it_is_refused_rather_than_hung(self) -> None:
        server = MCPServer(asking_agent())

        async with connect_modern(server, raise_exceptions=False, elicitation_callback=declares_elicitation) as session:
            handle, _ = await _paused_conversation(session)

            second = await asyncio.wait_for(
                ask(session, "meanwhile", conversation=handle),
                timeout=NEVER_ON_A_PASSING_RUN,
            )

        assert isinstance(second, CallToolResult)
        assert second.is_error is True
        assert "waiting on an answer" in first_text(second)

    async def test_answering_the_paused_call_frees_the_conversation(self) -> None:
        """The refusal lasts exactly as long as the pause does."""
        server = MCPServer(asking_agent())

        async with connect_modern(server, raise_exceptions=False, elicitation_callback=declares_elicitation) as session:
            handle, paused = await _paused_conversation(session)
            await answer(session, paused, accepting("green"), message="again", conversation=handle)

            after = await asyncio.wait_for(
                ask(session, "meanwhile", conversation=handle),
                timeout=NEVER_ON_A_PASSING_RUN,
            )

        assert isinstance(after, InputRequiredResult), "the conversation was still refusing calls"


async def _call_turn(
    executor: AgentExecutor, *, conversation: str | None = None, paused: InputRequiredResult | None = None
) -> CallToolResult | InputRequiredResult:
    """Start a modern turn or answer the question returned by the previous round."""
    ctx = request_context(protocol_version=LATEST_MODERN_VERSION)
    if paused is None:
        return await executor.call("ask", message="go", conversation=conversation, request_context=ctx)

    assert paused.request_state is not None
    return await executor.call(
        "ask",
        message="go",
        conversation=conversation,
        request_context=ctx,
        **retry_arguments(paused, accepting("blue")),
    )


async def _cancel_at_gate(gate: Gate, task: asyncio.Task[CallToolResult | InputRequiredResult]) -> None:
    try:
        await gate.wait_until_running(timeout=NEVER_ON_A_PASSING_RUN)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(task), timeout=NEVER_ON_A_PASSING_RUN)
    finally:
        gate.release()


@pytest.mark.asyncio
class TestARoundThatDiesLeavesNothingBehind:
    """A cancelled round must not strand the run it was driving.

    A held run in no registry can be reached by nothing — no retry, no sweep, no
    eviction — so it would hold its conversation's lock for the life of the process.
    """

    async def test_a_cancelled_first_round_reclaims_the_run_it_started(self) -> None:
        gate = Gate()
        asked = Asked()
        store = SessionStore()
        async with store.fresh() as convo:
            handle = convo.handle
        assert handle is not None
        executor = AgentExecutor(
            asking_agent(asked, before_input=gate),
            stream_progress=False,
            session_store=store,
            paused_runs=PausedRuns(ttl=1000.0),
        )

        round_one = asyncio.create_task(_call_turn(executor, conversation=handle))
        await _cancel_at_gate(gate, round_one)

        # The cancelled turn must not keep the conversation busy or hold its lock.
        async with asyncio.timeout(NEVER_ON_A_PASSING_RUN):
            retry = await _call_turn(executor, conversation=handle)
            assert isinstance(retry, InputRequiredResult)
            result = await _call_turn(executor, conversation=handle, paused=retry)
        assert asked.outcomes == ["CancelledError", "answered"]
        assert isinstance(result, CallToolResult)
        assert not result.is_error

    async def test_a_cancelled_resume_puts_the_run_back(self) -> None:
        """The client's state still names this run, so a later retry must find it."""
        gate = Gate()
        asked = Asked()
        executor = AgentExecutor(
            asking_agent(asked, after_input=gate), stream_progress=False, paused_runs=PausedRuns(ttl=1000.0)
        )
        paused = await _call_turn(executor)
        assert isinstance(paused, InputRequiredResult)

        resume = asyncio.create_task(_call_turn(executor, paused=paused))
        await _cancel_at_gate(gate, resume)

        result = await asyncio.wait_for(_call_turn(executor, paused=paused), timeout=NEVER_ON_A_PASSING_RUN)
        assert isinstance(result, CallToolResult)
        assert not result.is_error
        assert asked.answers == ["blue"]
        assert asked.runs == 1

    async def test_shutdown_reclaims_every_held_run(self) -> None:
        """Nothing else does: retention is swept on the next call, and there is none."""
        runs = PausedRuns(ttl=1000.0)
        gate = Gate()
        turns = [SuspendedTurn(conversation=None, stream=MemoryStream(), created=runs.now()) for _ in range(3)]
        for turn in turns:
            turn.start(held_turn(gate))
            runs.register(turn)
        await gate.wait_until_running(3)

        runs.reclaim_all()

        for turn in turns:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(turn.advance(), timeout=NEVER_ON_A_PASSING_RUN)

    async def test_the_http_app_reclaims_them_from_its_lifespan(self) -> None:
        """The wiring, not the registry: a server torn down must take its runs with it."""
        server = MCPServer(asking_agent())
        gate = Gate()
        turn = SuspendedTurn(conversation=None, stream=MemoryStream(), created=server._paused_runs.now())
        turn.start(held_turn(gate))
        server._paused_runs.register(turn)
        await gate.wait_until_running()

        await _drive_asgi_lifespan(server)

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(turn.advance(), timeout=NEVER_ON_A_PASSING_RUN)


@pytest.mark.asyncio
async def test_a_paused_turn_is_not_idle_evicted_between_its_own_rounds() -> None:
    """Resuming keeps the conversation alive; uncounted, a turn asking several questions ages out mid-question."""
    clock = Clock()
    store = SessionStore(ttl=10.0, clock=clock)
    async with store.fresh() as convo:
        handle = convo.handle
    assert handle is not None

    executor = AgentExecutor(
        asking_agent(questions=("First?", "Second?")),
        stream_progress=False,
        session_store=store,
        paused_runs=PausedRuns(ttl=1000.0),
    )
    first = await _call_turn(executor, conversation=handle)
    assert isinstance(first, InputRequiredResult)

    clock.advance(8.0)
    second = await _call_turn(executor, conversation=handle, paused=first)
    assert isinstance(second, InputRequiredResult)
    clock.advance(8.0)

    # Sixteen seconds since the conversation was created, eight since it was
    # last used. A fresh conversation is what sweeps the registry.
    async with store.fresh():
        pass
    async with store.by_handle(handle) as continued:
        assert continued.stream.id == convo.stream.id

    result = await _call_turn(executor, conversation=handle, paused=second)
    assert isinstance(result, CallToolResult)
    assert not result.is_error
    assert handle_of(result) == handle


async def _drive_asgi_lifespan(server: MCPServer) -> None:
    """Start and then shut down ``server``'s ASGI app, as a host would."""
    events: list[Message] = [{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}]
    sent: list[Message] = []

    async def receive() -> Message:
        return events.pop(0) if events else {"type": "lifespan.shutdown"}

    async def send(message: Message) -> None:
        sent.append(message)

    await server({"type": "lifespan", "asgi": {"version": "3.0"}}, receive, send)
    assert [m["type"] for m in sent] == ["lifespan.startup.complete", "lifespan.shutdown.complete"], sent
