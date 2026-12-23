# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio

import acp
import pytest
from acp import schema
from fast_depends.pydantic import PydanticSerializer

from ag2 import Agent
from ag2.acp import ACPAgent, SessionConfig, StaticTokenAuth
from ag2.acp.testing import connect
from ag2.config.openai.mappers import convert_messages
from ag2.events import BaseEvent, ToolCallEvent, ToolCallsEvent, ToolResultEvent, ToolResultsEvent
from ag2.history import CANCELLED_TOOL_RESULT
from ag2.testing import Gate, TestConfig
from test.acp._helpers import start_busy_turn


@pytest.mark.asyncio
class TestCancel:
    async def test_a_cancelled_turn_reports_the_cancelled_stop_reason(self) -> None:
        gate = Gate()
        agent = Agent("workie", config=TestConfig(gate, "never delivered"))

        async with connect(ACPAgent(agent)) as (conn, _):
            session = await conn.new_session(cwd="/tmp")
            turn = asyncio.create_task(
                conn.prompt(session_id=session.session_id, prompt=[schema.TextContentBlock(type="text", text="slow")])
            )
            await gate.wait_until_running()

            await conn.cancel(session_id=session.session_id)
            response = await turn

        assert response.stop_reason == "cancelled"

    async def test_the_agent_never_completes_a_cancelled_turn(self) -> None:
        gate = Gate()
        agent = Agent("workie", config=TestConfig(gate, "never delivered"))

        async with connect(ACPAgent(agent)) as (conn, recorder):
            session = await conn.new_session(cwd="/tmp")
            turn = asyncio.create_task(
                conn.prompt(session_id=session.session_id, prompt=[schema.TextContentBlock(type="text", text="slow")])
            )
            await gate.wait_until_running()

            await conn.cancel(session_id=session.session_id)
            await turn

        assert "never delivered" not in recorder.agent_texts_for(session.session_id)

    async def test_updates_already_sent_are_not_retracted(self) -> None:
        """Cancelling stops the turn; it does not undo what the Client already saw."""
        gate = Gate()
        config = TestConfig("first turn text", gate, "second turn text", persistent=True)

        async with connect(ACPAgent(Agent("workie", config=config))) as (conn, recorder):
            session = await conn.new_session(cwd="/tmp")

            # A completed turn first, so there is delivered history to preserve.
            await conn.prompt(
                session_id=session.session_id, prompt=[schema.TextContentBlock(type="text", text="first")]
            )
            delivered = list(recorder.updates_for(session.session_id))

            turn = asyncio.create_task(
                conn.prompt(session_id=session.session_id, prompt=[schema.TextContentBlock(type="text", text="second")])
            )
            await gate.wait_until_running()
            await conn.cancel(session_id=session.session_id)
            await turn

        assert recorder.updates_for(session.session_id)[: len(delivered)] == delivered

    async def test_cancelling_one_session_leaves_another_running(self) -> None:
        gate = Gate()
        config = TestConfig(gate, "reply")

        async with connect(ACPAgent(Agent("workie", config=config))) as (conn, _):
            cancelled = await conn.new_session(cwd="/tmp")
            other = await conn.new_session(cwd="/tmp")

            async with asyncio.TaskGroup() as tasks:
                held = tasks.create_task(
                    conn.prompt(
                        session_id=cancelled.session_id, prompt=[schema.TextContentBlock(type="text", text="slow")]
                    )
                )
                survivor = tasks.create_task(
                    conn.prompt(session_id=other.session_id, prompt=[schema.TextContentBlock(type="text", text="fine")])
                )
                await gate.wait_until_running(2)
                await conn.cancel(session_id=cancelled.session_id)
                response = await asyncio.wait_for(held, timeout=5)
                assert response.stop_reason == "cancelled"
                assert gate.running == 1
                gate.release()

        assert survivor.result().stop_reason == "end_turn"

    async def test_cancelling_an_unknown_session_is_ignored(self) -> None:
        """``session/cancel`` is a notification — there is no channel for an error."""
        async with connect(ACPAgent(Agent("workie", config=TestConfig("ok")))) as (conn, _):
            await conn.cancel(session_id="never-issued")

            session = await conn.new_session(cwd="/tmp")
            response = await conn.prompt(
                session_id=session.session_id, prompt=[schema.TextContentBlock(type="text", text="hi")]
            )

        assert response.stop_reason == "end_turn"

    async def test_a_session_is_usable_again_after_a_cancel(self) -> None:
        gate = Gate()
        config = TestConfig(gate, "after cancel")

        async with connect(ACPAgent(Agent("workie", config=config))) as (conn, _):
            session = await conn.new_session(cwd="/tmp")
            held = asyncio.create_task(
                conn.prompt(session_id=session.session_id, prompt=[schema.TextContentBlock(type="text", text="slow")])
            )
            await gate.wait_until_running()
            await conn.cancel(session_id=session.session_id)
            await held

            gate.release()
            response = await conn.prompt(
                session_id=session.session_id, prompt=[schema.TextContentBlock(type="text", text="again")]
            )

        assert response.stop_reason == "end_turn"


@pytest.mark.asyncio
class TestBusySession:
    async def test_a_second_prompt_waits_rather_than_interleaving(self) -> None:
        gate = Gate()
        config = TestConfig(gate, "first", "second", persistent=True)

        async with connect(ACPAgent(Agent("workie", config=config))) as (conn, _):
            session = await conn.new_session(cwd="/tmp")
            first = asyncio.create_task(
                conn.prompt(session_id=session.session_id, prompt=[schema.TextContentBlock(type="text", text="one")])
            )
            await gate.wait_until_running()
            second = asyncio.create_task(
                conn.prompt(session_id=session.session_id, prompt=[schema.TextContentBlock(type="text", text="two")])
            )
            await asyncio.sleep(0.01)

            assert not second.done()  # queued behind the running turn

            gate.release()
            assert (await first).stop_reason == "end_turn"
            assert (await second).stop_reason == "end_turn"

    async def test_a_cancel_drops_prompts_queued_behind_the_running_turn(self) -> None:
        gate = Gate()
        config = TestConfig(gate, "first", "second", persistent=True)

        async with connect(ACPAgent(Agent("workie", config=config))) as (conn, _):
            session = await conn.new_session(cwd="/tmp")
            first = asyncio.create_task(
                conn.prompt(session_id=session.session_id, prompt=[schema.TextContentBlock(type="text", text="one")])
            )
            await gate.wait_until_running()
            second = asyncio.create_task(
                conn.prompt(session_id=session.session_id, prompt=[schema.TextContentBlock(type="text", text="two")])
            )
            await asyncio.sleep(0.01)

            await conn.cancel(session_id=session.session_id)

            assert (await first).stop_reason == "cancelled"
            assert (await second).stop_reason == "cancelled"

    async def test_the_queue_is_bounded(self) -> None:
        gate = Gate()
        config = TestConfig(gate, "reply")
        server = ACPAgent(Agent("workie", config=config), sessions=SessionConfig(max_queued=2))

        async with connect(server) as (conn, _):
            session = await conn.new_session(cwd="/tmp")
            running = asyncio.create_task(
                conn.prompt(session_id=session.session_id, prompt=[schema.TextContentBlock(type="text", text="one")])
            )
            await gate.wait_until_running()

            queued = [
                asyncio.create_task(
                    conn.prompt(
                        session_id=session.session_id, prompt=[schema.TextContentBlock(type="text", text="more")]
                    )
                )
                for _ in range(2)
            ]
            await asyncio.sleep(0.01)

            with pytest.raises(acp.RequestError):
                await conn.prompt(
                    session_id=session.session_id, prompt=[schema.TextContentBlock(type="text", text="overflow")]
                )

            gate.release()
            await running
            await asyncio.gather(*queued)


@pytest.mark.asyncio
class TestCancelLeavesAUsableSession:
    """Cancelling is meant to be recoverable, so it must not corrupt history.

    A cancel can land between a tool call and its result. Providers reject an
    assistant tool-call with nothing answering it, so a session left in that
    shape would fail on its *next* prompt — turning a normal stop into a broken
    conversation.
    """

    @staticmethod
    async def _cancel_mid_tool() -> list[BaseEvent]:
        gate = Gate()
        agent = Agent("workie", config=TestConfig(ToolCallEvent(name="pause"), "done"), tools=[gate.pause])
        server = ACPAgent(agent)
        async with connect(server) as (conn, _):
            sid = (await conn.new_session(cwd="/tmp")).session_id
            turn = asyncio.create_task(
                conn.prompt(session_id=sid, prompt=[schema.TextContentBlock(type="text", text="go")])
            )
            await gate.wait_until_running()
            await conn.cancel(session_id=sid)
            assert (await turn).stop_reason == "cancelled"
            session = await server.sessions.get(sid)
            return list(await server.sessions.stream(session).history.get_events())

    async def test_every_tool_call_is_answered_after_a_cancel(self) -> None:
        events = await self._cancel_mid_tool()

        calls = {c.id for e in events if isinstance(e, ToolCallsEvent) for c in e.calls}
        answered = {r.parent_id for e in events if isinstance(e, ToolResultsEvent) for r in e.results}
        assert calls and calls <= answered

    async def test_the_synthetic_result_says_what_happened(self) -> None:
        events = await self._cancel_mid_tool()

        [results] = [e for e in events if isinstance(e, ToolResultsEvent)]
        assert CANCELLED_TOOL_RESULT in str(results.results[0].result)

    async def test_the_repaired_history_converts_for_a_strict_provider(self) -> None:
        """The failure this prevents: OpenAI rejects an unanswered tool call."""
        events = await self._cancel_mid_tool()

        messages = convert_messages([], events, PydanticSerializer())
        orphans = [
            message
            for index, message in enumerate(messages)
            if message.get("role") == "assistant"
            and message.get("tool_calls")
            and (index + 1 >= len(messages) or messages[index + 1].get("role") != "tool")
        ]
        assert orphans == []

    async def test_nothing_is_appended_when_no_tool_was_pending(self) -> None:
        """A cancel between turns must not invent results for calls already answered."""
        gate = Gate()
        server = ACPAgent(Agent("workie", config=TestConfig(gate, "never delivered")))

        async with connect(server) as (conn, _):
            session = await conn.new_session(cwd="/tmp")
            turn = asyncio.create_task(
                conn.prompt(session_id=session.session_id, prompt=[schema.TextContentBlock(type="text", text="hi")])
            )
            await gate.wait_until_running()
            await conn.cancel(session_id=session.session_id)
            await turn

            live = await server.sessions.get(session.session_id)
            events = list(await server.sessions.stream(live).history.get_events())

        assert [e for e in events if isinstance(e, ToolResultsEvent)] == []


@pytest.mark.asyncio
class TestCancelIsScoped:
    """Cancelling mutates someone's conversation, so it needs the same authority."""

    async def test_an_uninitialized_reconnect_cannot_cancel(self) -> None:
        server = ACPAgent(Agent("workie", config=TestConfig("ok")), auth=StaticTokenAuth("s3cret"))

        async with connect(server) as (conn, _):
            await conn.authenticate(method_id="token", token="s3cret")
            session = await conn.new_session(cwd="/tmp")
            task = await start_busy_turn(await server.sessions.get(session.session_id))

            async with connect(server, initialize=False) as (intruder, _):
                await intruder.cancel(session_id=session.session_id)
                await asyncio.sleep(0.05)

            assert not task.done()
            task.cancel()

    async def test_an_unauthenticated_connection_cannot_cancel(self) -> None:
        """Initialized is not enough — cancelling needs the credential too.

        The session is created through the store rather than the protocol,
        because a connection that has not authenticated cannot create one; the
        point here is only that a *cancel* from it is refused.
        """
        server = ACPAgent(Agent("workie", config=TestConfig("ok")), auth=StaticTokenAuth("s3cret"))

        async with connect(server) as (conn, _):
            session = await server.sessions.create()
            task = await start_busy_turn(session)

            await conn.cancel(session_id=session.session_id)
            await asyncio.sleep(0.05)

            assert not task.done()
            task.cancel()

    async def test_an_authenticated_connection_can_still_cancel(self) -> None:
        server = ACPAgent(Agent("workie", config=TestConfig("ok")), auth=StaticTokenAuth("s3cret"))

        async with connect(server) as (conn, _):
            await conn.authenticate(method_id="token", token="s3cret")
            session = await conn.new_session(cwd="/tmp")
            task = await start_busy_turn(await server.sessions.get(session.session_id))

            await conn.cancel(session_id=session.session_id)
            await asyncio.sleep(0.05)

            assert task.cancelled()


@pytest.mark.asyncio
async def test_a_prompt_racing_the_repair_still_sees_valid_history() -> None:
    """The repair rewrites the whole transcript, so no turn may run alongside it."""
    gate = Gate()
    agent = Agent(
        "workie",
        config=TestConfig(ToolCallEvent(name="pause"), "second", persistent=True),
        tools=[gate.pause],
    )
    server = ACPAgent(agent)

    async with connect(server) as (conn, _):
        session = await conn.new_session(cwd="/tmp")
        first = asyncio.create_task(
            conn.prompt(session_id=session.session_id, prompt=[schema.TextContentBlock(type="text", text="go")])
        )
        await gate.wait_until_running()

        # Fire the follow-up prompt without waiting for the repair to finish.
        cancelling = asyncio.create_task(conn.cancel(session_id=session.session_id))
        second = asyncio.create_task(
            conn.prompt(session_id=session.session_id, prompt=[schema.TextContentBlock(type="text", text="again")])
        )
        await first
        await cancelling
        await second

        live = await server.sessions.get(session.session_id)
        events = list(await server.sessions.stream(live).history.get_events())

    calls = {c.id for e in events if isinstance(e, ToolCallsEvent) for c in e.calls}
    answered = {r.parent_id for e in events if isinstance(e, ToolResultsEvent) for r in e.results}
    assert calls and calls <= answered


@pytest.mark.asyncio
class TestParallelToolCancellation:
    """A half-finished parallel batch must still serialize to valid history.

    Providers pair every tool call with a tool result. If one tool of a batch
    completed and another was cancelled, the repair has to emit results for the
    *whole* batch — the completed one included — or the transcript ends up with
    more calls than results and the next prompt is rejected.
    """

    @staticmethod
    async def _cancel_after_first_result() -> list[BaseEvent]:
        gate = Gate()
        agent = Agent(
            "workie",
            config=TestConfig([ToolCallEvent(name="fast"), ToolCallEvent(name="pause")], "done"),
            tools=[gate.pause],
        )

        @agent.tool
        async def fast() -> str:
            """Returns straight away."""
            return "quick result"

        server = ACPAgent(agent)
        async with connect(server) as (conn, _):
            sid = (await conn.new_session(cwd="/tmp")).session_id
            stream = server.sessions.stream(await server.sessions.get(sid))
            async with stream.get(ToolResultEvent) as first_result:
                turn = asyncio.create_task(
                    conn.prompt(session_id=sid, prompt=[schema.TextContentBlock(type="text", text="go")])
                )
                await gate.wait_until_running()
                await asyncio.wait_for(first_result, timeout=5)
            await conn.cancel(session_id=sid)
            assert (await turn).stop_reason == "cancelled"
            return list(await stream.history.get_events())

    async def test_every_call_in_the_batch_is_answered(self) -> None:
        events = await self._cancel_after_first_result()

        calls = {c.id for e in events if isinstance(e, ToolCallsEvent) for c in e.calls}
        answered = {r.parent_id for e in events if isinstance(e, ToolResultsEvent) for r in e.results}
        assert len(calls) == 2
        assert calls == answered

    async def test_the_completed_result_is_kept_not_overwritten(self) -> None:
        events = await self._cancel_after_first_result()

        rendered = str([r.result for e in events if isinstance(e, ToolResultsEvent) for r in e.results])
        assert "quick result" in rendered
        assert CANCELLED_TOOL_RESULT in rendered

    async def test_calls_and_results_balance_for_a_strict_provider(self) -> None:
        events = await self._cancel_after_first_result()

        messages = convert_messages([], events, PydanticSerializer())
        calls = sum(1 for m in messages if m["role"] == "assistant" for _ in m.get("tool_calls") or ())
        results = sum(1 for m in messages if m.get("role") == "tool")
        assert calls == results == 2


@pytest.mark.asyncio
class TestConnectionWideLimits:
    """Per-session bounds cannot see each other; these bound the connection.

    Without them a Client can open the full session cap and start a paid turn in
    every one at once.
    """

    async def test_concurrent_turns_are_capped_across_sessions(self) -> None:
        probe = Gate()
        server = ACPAgent(
            Agent("workie", config=TestConfig(probe, "ok")),
            sessions=SessionConfig(max_concurrent_turns=3, max_active_prompts=6),
        )

        async with connect(server) as (conn, _):
            ids = [(await conn.new_session(cwd="/tmp")).session_id for _ in range(6)]
            turns = [
                asyncio.create_task(
                    conn.prompt(session_id=sid, prompt=[schema.TextContentBlock(type="text", text="go")])
                )
                for sid in ids
            ]
            try:
                await probe.wait_until_running(3)
                await asyncio.sleep(0.1)

                assert probe.peak == 3
            finally:
                probe.release()
            responses = await asyncio.gather(*turns)

        assert [r.stop_reason for r in responses] == ["end_turn"] * 6

    async def test_prompts_past_the_cap_wait_rather_than_fail(self) -> None:
        """A burst across separate conversations is traffic, not abuse."""
        probe = Gate()
        server = ACPAgent(
            Agent("workie", config=TestConfig(probe, "ok")),
            sessions=SessionConfig(max_concurrent_turns=2, max_active_prompts=6),
        )

        async with connect(server) as (conn, _):
            ids = [(await conn.new_session(cwd="/tmp")).session_id for _ in range(5)]
            turns = [
                asyncio.create_task(
                    conn.prompt(session_id=sid, prompt=[schema.TextContentBlock(type="text", text="go")])
                )
                for sid in ids
            ]
            try:
                await probe.wait_until_running(2)
                await asyncio.sleep(0.1)

                assert not any(t.done() for t in turns)
            finally:
                probe.release()
            responses = await asyncio.gather(*turns)

        assert all(r.stop_reason == "end_turn" for r in responses)

    async def test_admission_is_refused_past_max_active_prompts(self) -> None:
        probe = Gate()
        server = ACPAgent(
            Agent("workie", config=TestConfig(probe, "ok")),
            sessions=SessionConfig(max_concurrent_turns=2, max_active_prompts=4),
        )

        async with connect(server) as (conn, _):
            ids = [(await conn.new_session(cwd="/tmp")).session_id for _ in range(5)]
            turns = [
                asyncio.create_task(
                    conn.prompt(session_id=sid, prompt=[schema.TextContentBlock(type="text", text="go")])
                )
                for sid in ids[:4]
            ]
            try:
                await probe.wait_until_running(2)

                with pytest.raises(acp.RequestError):
                    await conn.prompt(session_id=ids[4], prompt=[schema.TextContentBlock(type="text", text="go")])
            finally:
                probe.release()
            await asyncio.gather(*turns)

    async def test_a_slot_frees_up_once_a_turn_finishes(self) -> None:
        server = ACPAgent(
            Agent("workie", config=TestConfig("ok")),
            sessions=SessionConfig(max_concurrent_turns=1, max_active_prompts=2),
        )

        async with connect(server) as (conn, _):
            first = await conn.new_session(cwd="/tmp")
            second = await conn.new_session(cwd="/tmp")

            a = await conn.prompt(session_id=first.session_id, prompt=[schema.TextContentBlock(type="text", text="a")])
            b = await conn.prompt(session_id=second.session_id, prompt=[schema.TextContentBlock(type="text", text="b")])

        assert (a.stop_reason, b.stop_reason) == ("end_turn", "end_turn")
