# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent, DataInput, MemoryStream, TextInput, ToolResult, events, testing, tool
from ag2.history import (
    FINAL_TURN_SKIPPED_TOOL_RESULT,
    MemoryStorage,
    close_unanswered_tool_calls,
    unanswered_tool_calls,
)
from ag2.tools.types import ClientTool


@pytest.mark.asyncio
@pytest.mark.parametrize("persist_all", [False, True])
@pytest.mark.parametrize("position", ["only", "first", "last"])
@pytest.mark.parametrize("structured", [False, True])
async def test_final_tool_history_retains_completed_batch(persist_all: bool, position: str, structured: bool) -> None:
    part = DataInput({"status": "sent"}) if structured else TextInput("sent")

    @tool
    def finish() -> ToolResult:
        return ToolResult(part, final=True, metadata={"delivery": "complete"})

    @tool
    def lookup() -> str:
        return "lookup result"

    calls = [events.ToolCallEvent("finish", id="final-call")]
    result = ToolResult(part, final=True, metadata={"delivery": "complete"})
    expected_results = [events.ToolResultEvent.from_call(calls[0], result)]
    if position != "only":
        sibling = events.ToolCallEvent("lookup", id="lookup-call")
        index = 0 if position == "last" else 1
        calls.insert(index, sibling)
        expected_results.insert(index, events.ToolResultEvent.from_call(sibling, "lookup result"))

    storage = MemoryStorage()
    stream = MemoryStream(storage, persist_all=persist_all)
    config = testing.TrackingConfig(testing.TestConfig(calls, "second reply", persistent=True))
    agent = Agent("assistant", config=config, tools=[finish, lookup])

    reply = await agent.ask("first turn", stream=stream)

    content = '{"status":"sent"}' if structured else "sent"
    assert reply.body == content
    assert len(config.calls) == 1
    transcript = [
        events.ModelResponse(tool_calls=events.ToolCallsEvent(calls)),
        events.ToolResultsEvent(expected_results),
        events.ModelResponse(events.ModelMessage(content, metadata=result.metadata), response_force=True),
    ]
    assert await stream.history.where(events.ModelResponse | events.ToolResultsEvent).all() == transcript

    follow_up = await reply.ask("second turn")

    assert follow_up.body == "second reply"
    _, second_turn = config.calls
    assert second_turn.messages[-1] == events.ModelRequest([TextInput("second turn")])
    assert [
        m for m in second_turn.messages if isinstance(m, (events.ModelResponse, events.ToolResultsEvent))
    ] == transcript

    # A fresh stream sharing the storage can replay the complete batch too.
    restored = MemoryStream(storage, id=stream.id)
    [batch] = await restored.history.where(events.ToolResultsEvent).all()
    assert batch.results == expected_results
    assert [r.name for r in batch.results if r.result.final] == ["finish"]
    before_repair = list(await restored.history.get_events())
    assert await close_unanswered_tool_calls(restored.history, result="interrupted") == 0
    assert list(await restored.history.get_events()) == before_repair


@pytest.mark.asyncio
@pytest.mark.parametrize("final_first", [False, True])
async def test_final_tool_history_retains_sibling_errors(final_first: bool) -> None:
    @tool
    def finish() -> ToolResult:
        return ToolResult("sent", final=True)

    @tool
    def fail() -> str:
        raise ValueError("lookup failed")

    calls = [events.ToolCallEvent("finish"), events.ToolCallEvent("fail")]
    if not final_first:
        calls.reverse()
    stream = MemoryStream()
    config = testing.TrackingConfig(testing.TestConfig(calls, "second reply", raise_tool_errors=False, persistent=True))
    agent = Agent("assistant", config=config, tools=[finish, fail])

    reply = await agent.ask("first turn", stream=stream)
    assert reply.body == "sent"
    assert len(config.calls) == 1
    follow_up = await reply.ask("second turn")

    expected = events.ToolResultsEvent([
        events.ToolResultEvent.from_call(call, ToolResult("sent", final=True))
        if call.name == "finish"
        else events.ToolErrorEvent.from_call(call, ValueError("lookup failed"))
        for call in calls
    ])
    assert follow_up.body == "second reply"
    _, second_turn = config.calls
    assert [m for m in second_turn.messages if isinstance(m, events.ToolResultsEvent)] == [expected]
    assert await stream.history.where(events.ToolResultsEvent).all() == [expected]


@pytest.mark.asyncio
async def test_final_tool_history_preserves_first_final_reply() -> None:
    @tool
    def finish(message: str) -> ToolResult:
        return ToolResult(message, final=True)

    calls = [
        events.ToolCallEvent("finish", arguments='{"message":"first"}'),
        events.ToolCallEvent("finish", arguments='{"message":"second"}'),
    ]
    config = testing.TrackingConfig(testing.TestConfig(calls))
    stream = MemoryStream()
    agent = Agent("assistant", config=config, tools=[finish])

    reply = await agent.ask("first turn", stream=stream)

    assert reply.body == "first"
    assert len(config.calls) == 1
    [batch] = await stream.history.where(events.ToolResultsEvent).all()
    assert batch.results == [
        events.ToolResultEvent.from_call(calls[0], ToolResult("first", final=True)),
        events.ToolResultEvent.from_call(calls[1], ToolResult("second", final=True)),
    ]
    assert all(r.result.final for r in batch.results)


@pytest.mark.asyncio
@pytest.mark.parametrize("final_first", [False, True])
async def test_final_tool_history_closes_client_calls(final_first: bool) -> None:
    @tool
    def finish() -> ToolResult:
        return ToolResult("sent", final=True)

    client_tool = ClientTool(schema={"function": {"name": "pick_file", "description": "desc", "parameters": {}}})
    calls = [events.ToolCallEvent("finish", id="final-call"), events.ToolCallEvent("pick_file", id="client-call")]
    if not final_first:
        calls.reverse()
    stream = MemoryStream()
    config = testing.TrackingConfig(testing.TestConfig(calls, "second reply", persistent=True))
    agent = Agent("assistant", config=config, tools=[finish, client_tool])

    reply = await agent.ask("first turn", stream=stream)

    assert reply.body == "sent"
    assert not isinstance(reply.response, events.ClientToolHandoff)
    assert len(config.calls) == 1
    expected = events.ToolResultsEvent([
        events.ToolResultEvent.from_call(call, ToolResult("sent", final=True))
        if call.name == "finish"
        else events.ToolResultEvent.from_call(call, FINAL_TURN_SKIPPED_TOOL_RESULT)
        for call in calls
    ])
    assert await stream.history.where(events.ToolResultsEvent).all() == [expected]
    assert unanswered_tool_calls(list(await stream.history.get_events())) == set()

    follow_up = await reply.ask("second turn")

    assert follow_up.body == "second reply"
    _, second_turn = config.calls
    assert [m for m in second_turn.messages if isinstance(m, events.ToolResultsEvent)] == [expected]
