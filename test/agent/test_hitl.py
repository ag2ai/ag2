# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import copy
import pickle
import threading
from collections.abc import Callable

import pytest

from ag2 import Agent, Context, MemoryStream, tool
from ag2.events import HumanInputRequest, HumanMessage, ToolCallEvent, ToolCallsEvent, ToolResultEvent, ToolResultsEvent
from ag2.exceptions import (
    HumanInputError,
    HumanInputFailedError,
    HumanInputNotProvidedError,
    HumanInputTimeoutError,
)
from ag2.history import HUMAN_INPUT_ABANDONED_TOOL_RESULT
from ag2.hitl import HumanHook
from ag2.middleware import approval_required
from ag2.testing import Gate, TestConfig, TrackingConfig
from ag2.tools.subagents import subagent_tool


async def ask_human(ctx: Context) -> str:
    return await ctx.input("Proceed?", timeout=1.0)


def answer(event: HumanInputRequest) -> HumanMessage:
    return HumanMessage(f"Answer to {event.content}")


async def async_answer(event: HumanInputRequest) -> HumanMessage:
    return answer(event)


@pytest.mark.asyncio
class TestHumanInput:
    @pytest.mark.parametrize("hook", [answer, async_answer])
    async def test_tool_receives_answer_to_its_question(self, hook: HumanHook) -> None:
        call = ToolCallEvent(name="ask_human")
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("test", config=config, tools=[ask_human], hitl_hook=hook)

        await agent.ask("Hi!")

        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "Answer to Proceed?")])

    async def test_decorator_warns_and_replaces_the_previous_hook(self) -> None:
        original_call = ToolCallEvent(name="ask_human")
        replacement_call = ToolCallEvent(name="ask_human")
        config = TrackingConfig(TestConfig(original_call, "done", replacement_call, "done"))
        agent = Agent("test", config=config, tools=[ask_human])

        @agent.hitl_hook
        def original(event: HumanInputRequest) -> HumanMessage:
            return HumanMessage("first")

        reply = await agent.ask("Hi!")
        with pytest.warns(RuntimeWarning, match="already set HITL hook"):
            agent.hitl_hook(answer)
        await reply.ask("Again")

        _, first, _, second = config.calls
        assert first.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(original_call, "first")])
        assert second.messages[-1] == ToolResultsEvent([
            ToolResultEvent.from_call(replacement_call, "Answer to Proceed?")
        ])


class ApprovalQueueDownError(RuntimeError):
    """The application's approval channel failed."""


def lenient_config(tool_name: str, arguments: str = "{}") -> TestConfig:
    # Let the model answer around ordinary tool errors. Otherwise TestConfig itself
    # re-raises them, masking a failure to abort the turn at the human-input boundary.
    return TestConfig(ToolCallEvent(name=tool_name, arguments=arguments), "done", raise_tool_errors=False)


@pytest.mark.asyncio
class TestChannelFailureEndsTheTurn:
    async def test_missing_hook_prevents_a_second_model_call(self) -> None:
        config = TrackingConfig(lenient_config("ask_human"))
        agent = Agent("test", config=config, tools=[ask_human])

        with pytest.raises(HumanInputNotProvidedError):
            await agent.ask("Hi!")

        assert len(config.calls) == 1

    @pytest.mark.parametrize("error", [ApprovalQueueDownError("queue unavailable"), TimeoutError("upstream timeout")])
    async def test_hook_failure_including_its_own_timeout_keeps_the_cause(self, error: Exception) -> None:
        def fail(event: HumanInputRequest) -> HumanMessage:
            raise error

        agent = Agent("test", config=lenient_config("ask_human"), tools=[ask_human], hitl_hook=fail)

        with pytest.raises(HumanInputFailedError) as caught:
            await agent.ask("Hi!")

        assert caught.value.cause is error
        assert caught.value.__cause__ is error

    @pytest.mark.timeout(5)
    async def test_question_deadline_cancels_the_waiting_hook(self) -> None:
        gate = Gate()

        async def ask_quickly(ctx: Context) -> str:
            return await ctx.input("Proceed?", timeout=0.05)

        async def wait_for_answer(event: HumanInputRequest) -> HumanMessage:
            await gate.pause()
            return HumanMessage("too late")

        agent = Agent("test", config=lenient_config("ask_quickly"), tools=[ask_quickly], hitl_hook=wait_for_answer)

        with pytest.raises(HumanInputTimeoutError) as caught:
            await agent.ask("Hi!")

        assert caught.value.timeout == 0.05
        assert gate.cancelled

    @pytest.mark.parametrize("late", [False, True], ids=["missing-hook", "late-approval"])
    async def test_unanswered_approval_never_releases_the_tool(self, late: bool) -> None:
        executed: list[str] = []

        async def deploy() -> str:
            executed.append("deployed")
            return "done"

        async def late_approval(event: HumanInputRequest) -> HumanMessage:
            await asyncio.sleep(1)
            return HumanMessage("y")

        agent = Agent(
            "test",
            config=lenient_config("deploy"),
            tools=[tool(deploy, middleware=[approval_required(timeout=0.05)])],
            hitl_hook=late_approval if late else None,
        )

        with pytest.raises(HumanInputTimeoutError if late else HumanInputNotProvidedError):
            await agent.ask("Hi!")

        assert executed == []

    async def test_tool_can_reraise_a_channel_failure(self) -> None:
        async def require_answer(ctx: Context) -> str:
            try:
                return await ask_human(ctx)
            except HumanInputNotProvidedError as exc:
                raise HumanInputFailedError(exc) from exc

        agent = Agent("test", config=lenient_config("require_answer"), tools=[require_answer])

        with pytest.raises(HumanInputFailedError) as caught:
            await agent.ask("Hi!")

        assert isinstance(caught.value.cause, HumanInputNotProvidedError)

    async def test_tool_can_handle_missing_input_and_continue(self) -> None:
        async def optional_answer(ctx: Context) -> str:
            try:
                return await ask_human(ctx)
            except HumanInputNotProvidedError:
                return "fallback"

        call = ToolCallEvent(name="optional_answer")
        config = TrackingConfig(TestConfig(call, "done", raise_tool_errors=False))
        agent = Agent("test", config=config, tools=[optional_answer])

        await agent.ask("Hi!")

        _, follow_up = config.calls
        assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "fallback")])

    async def test_unanswerable_delegated_question_ends_the_parent_turn(self) -> None:
        child = Agent("child", config=lenient_config("ask_human"), tools=[ask_human])
        config = TrackingConfig(lenient_config("delegate", '{"objective": "ask the human"}'))
        parent = Agent(
            "parent",
            config=config,
            tools=[subagent_tool(child, name="delegate", description="delegate to the child")],
        )

        with pytest.raises(HumanInputNotProvidedError):
            await parent.ask("Hi!")

        assert len(config.calls) == 1


async def assert_repaired_turn(agent: Agent, stream: MemoryStream, calls: list[ToolCallEvent]) -> None:
    """The next model call must see an answer for every abandoned call, not an orphaned tool request."""
    config = TrackingConfig(TestConfig("recovered", raise_tool_errors=False))
    reply = await agent.ask("Still there?", stream=stream, config=config)

    assert reply.body == "recovered"
    [follow_up] = config.calls
    assert [event for event in follow_up.messages if isinstance(event, (ToolCallsEvent, ToolResultsEvent))] == [
        ToolCallsEvent(calls),
        ToolResultsEvent([ToolResultEvent.from_call(call, HUMAN_INPUT_ABANDONED_TOOL_RESULT) for call in calls]),
    ]


@pytest.mark.asyncio
class TestAbandonedCalls:
    async def test_unanswered_call_is_closed_before_the_next_turn(self) -> None:
        stream = MemoryStream()
        call = ToolCallEvent(name="ask_human")
        agent = Agent("test", config=TestConfig(call, "done", raise_tool_errors=False), tools=[ask_human])

        with pytest.raises(HumanInputNotProvidedError):
            await agent.ask("Hi!", stream=stream)

        await assert_repaired_turn(agent, stream, [call])

    async def test_async_sibling_is_cancelled_before_the_failure_reaches_the_caller(self) -> None:
        gate = Gate()

        async def ask_after_start(ctx: Context) -> str:
            await gate.wait_until_running(timeout=1)
            return await ask_human(ctx)

        calls = [ToolCallEvent(name="ask_after_start"), ToolCallEvent(name="pause")]
        agent = Agent(
            "test", config=TestConfig(calls, "done", raise_tool_errors=False), tools=[ask_after_start, gate.pause]
        )
        stream = MemoryStream()

        try:
            with pytest.raises(HumanInputNotProvidedError):
                await agent.ask("Hi!", stream=stream)
            assert gate.cancelled
        finally:
            gate.release()
        await assert_repaired_turn(agent, stream, calls)

    async def test_late_sync_sibling_result_does_not_replace_the_stand_in(self) -> None:
        # A thread already running cannot be cancelled. Let it return only after ask has failed.
        started = threading.Event()
        release = threading.Event()
        done = threading.Event()

        async def ask_after_start(ctx: Context) -> str:
            assert await asyncio.to_thread(started.wait, 5)
            return await ask_human(ctx)

        def slow_side_effect() -> str:
            started.set()
            if release.wait(5):
                done.set()
            return "late result"

        calls = [ToolCallEvent(name="ask_after_start"), ToolCallEvent(name="slow_side_effect")]
        agent = Agent(
            "test", config=TestConfig(calls, "done", raise_tool_errors=False), tools=[ask_after_start, slow_side_effect]
        )
        stream = MemoryStream()

        try:
            with pytest.raises(HumanInputNotProvidedError):
                await agent.ask("Hi!", stream=stream)
        finally:
            release.set()

        assert await asyncio.to_thread(done.wait, 5)
        await assert_repaired_turn(agent, stream, calls)


@pytest.mark.parametrize(
    "error", [HumanInputFailedError(ApprovalQueueDownError("queue down")), HumanInputTimeoutError(1.5)]
)
@pytest.mark.parametrize(
    "roundtrip",
    [copy.copy, copy.deepcopy, lambda e: pickle.loads(pickle.dumps(e))],
    ids=["copy", "deepcopy", "pickle"],
)
def test_a_channel_failure_survives_a_round_trip(
    error: HumanInputError, roundtrip: Callable[[HumanInputError], HumanInputError]
) -> None:
    restored = roundtrip(error)

    assert str(restored) == str(error)
    if isinstance(error, HumanInputFailedError):
        assert isinstance(restored, HumanInputFailedError)
        assert isinstance(restored.cause, ApprovalQueueDownError)
    else:
        assert isinstance(restored, HumanInputTimeoutError)
        assert restored.timeout == 1.5
