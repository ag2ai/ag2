# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import threading
from typing import Annotated

import pytest
from fast_depends import Depends
from pydantic import BaseModel, ValidationError

from ag2 import Agent, Context, DataInput, ImageInput, MemoryStream, TextInput, ToolResult, events, testing, tool
from ag2.assembly import AssemblerMiddleware
from ag2.events import ToolResultsEvent
from ag2.exceptions import ToolNotFoundError
from ag2.middleware import HistoryLimiter, Middleware, TokenLimiter, ToolExecution, ToolResultType
from ag2.policies import SlidingWindowPolicy, TokenBudgetPolicy
from ag2.tools.subagents import subagent_tool
from ag2.tools.types import ClientTool
from ag2.types import SendableTable


@pytest.mark.asyncio
@pytest.mark.parametrize("threaded", [True, False])
async def test_execute_sync(context: Context, threaded: bool) -> None:
    calls: list[tuple[str, int, threading.Thread]] = []

    def my_func(a: str, b: int) -> str:
        calls.append((a, b, threading.current_thread()))
        return "tool executed"

    execute = tool(my_func) if threaded else tool(my_func, sync_to_thread=False)
    call = events.ToolCallEvent("my_func", arguments='{"a":"1","b":"2"}')
    result = await execute(call, context)

    assert result == events.ToolResultEvent.from_call(call, TextInput("tool executed"))
    [(a, b, thread)] = calls
    assert (a, b) == ("1", 2)
    assert (thread is not threading.current_thread()) == threaded


@pytest.mark.asyncio
async def test_execute_async(context: Context) -> None:
    calls: list[tuple[str, int]] = []

    @tool
    async def my_func(a: str, b: int) -> str:
        calls.append((a, b))
        return "tool executed"

    call = events.ToolCallEvent("my_func", arguments='{"a":"1","b":"2"}')
    result = await my_func(call, context)

    assert result == events.ToolResultEvent.from_call(call, TextInput("tool executed"))
    assert calls == [("1", 2)]


@pytest.mark.asyncio
async def test_invalid_arguments_do_not_execute_tool(context: Context) -> None:
    payments: list[int] = []

    @tool
    def pay(amount: int) -> str:
        payments.append(amount)
        return "sent"

    call = events.ToolCallEvent("pay", arguments='{"amount":"invalid"}')
    result = await pay(call, context)

    assert isinstance(result, events.ToolErrorEvent)
    assert result.parent_id == call.id
    assert isinstance(result.error, ValidationError)
    assert "amount" in str(result.error)
    assert payments == []


@pytest.mark.asyncio
async def test_return_model(context: Context) -> None:
    class Result(BaseModel):
        a: str

    @tool
    def my_func(a: str, b: int) -> Result:
        return Result(a=a * b)

    call = events.ToolCallEvent("my_func", arguments='{"a":"1","b":"2"}')
    result = await my_func(call, context)

    [part] = result.result.parts
    assert isinstance(part, DataInput)
    assert part.data == Result(a="11")


@pytest.mark.asyncio
async def test_return_result(context: Context) -> None:
    @tool
    def my_func() -> ToolResult:
        return ToolResult("Hi!", metadata={"language": "en"})

    call = events.ToolCallEvent("my_func")
    result = await my_func(call, context)

    assert result.result == ToolResult(TextInput("Hi!"), metadata={"language": "en"})
    assert not result.result.final


@pytest.mark.asyncio
async def test_tool_with_depends(context: Context) -> None:
    def dep(a: str) -> str:
        return a * 2

    @tool
    def my_func(a: str, b: Annotated[str, Depends(dep)]) -> str:
        return a + b

    call = events.ToolCallEvent("my_func", arguments='{"a":"1"}')
    result = await my_func(call, context)

    assert result == events.ToolResultEvent.from_call(call, TextInput("111"))


@pytest.mark.asyncio
async def test_tool_get_context(context: Context) -> None:
    @tool
    def my_func(a: str, context: Context) -> str:
        return "".join(context.prompt) + a

    context.prompt.append("prefix:")
    call = events.ToolCallEvent("my_func", arguments='{"a":"1"}')
    result = await my_func(call, context)

    assert result == events.ToolResultEvent.from_call(call, TextInput("prefix:1"))


@pytest.mark.asyncio
async def test_tool_get_context_by_random_name(context: Context) -> None:
    @tool
    def my_func(a: str, c: Context) -> str:
        return "".join(c.prompt) + a

    context.prompt.append("prefix:")
    call = events.ToolCallEvent("my_func", arguments='{"a":"1"}')
    result = await my_func(call, context)

    assert result == events.ToolResultEvent.from_call(call, TextInput("prefix:1"))


@pytest.mark.asyncio
class TestReturnInput:
    @pytest.fixture
    def config(self) -> testing.TrackingConfig:
        return testing.TrackingConfig(testing.TestConfig(events.ToolCallEvent("my_func"), "done"))

    async def test_tool_return_input(self, config: testing.TrackingConfig) -> None:
        @tool
        def my_func() -> DataInput:
            return DataInput({"a": "1"})

        agent = Agent("assistant", config=config, tools=[my_func])
        await agent.ask("Call my func")

        _, follow_up = config.calls
        batch = follow_up.messages[-1]
        assert isinstance(batch, ToolResultsEvent)
        [result] = batch.results
        assert result.result.parts == [DataInput({"a": "1"})]

    @pytest.mark.parametrize("data", [DataInput({"b": "2"}), {"b": "2"}], ids=["input", "mixed"])
    async def test_return_multiple_parts(self, config: testing.TrackingConfig, data: DataInput | SendableTable) -> None:
        @tool
        def my_func() -> ToolResult:
            return ToolResult(TextInput("Hi!"), data)

        agent = Agent("assistant", config=config, tools=[my_func])
        await agent.ask("Call my func")

        _, follow_up = config.calls
        batch = follow_up.messages[-1]
        assert isinstance(batch, ToolResultsEvent)
        [result] = batch.results
        assert result.result.parts == [TextInput("Hi!"), DataInput({"b": "2"})]

    async def test_text_input(self, config: testing.TrackingConfig) -> None:
        @tool
        def my_func() -> ToolResult:
            return ToolResult(TextInput("hello"), final=True)

        agent = Agent("assistant", config=config, tools=[my_func])
        reply = await agent.ask("Call my func")

        assert reply.body == "hello"
        assert len(config.calls) == 1

    async def test_data_input(self, config: testing.TrackingConfig) -> None:
        @tool
        def my_func() -> ToolResult:
            return ToolResult(DataInput({"a": "1"}), final=True)

        agent = Agent("assistant", config=config, tools=[my_func])
        reply = await agent.ask("Call my func")

        assert reply.body is not None
        assert json.loads(reply.body) == {"a": "1"}
        assert len(config.calls) == 1

    async def test_unsupported_input_type(self, config: testing.TrackingConfig) -> None:
        @tool
        def my_func() -> ToolResult:
            return ToolResult(ImageInput("https://example.com/img.png"), final=True)

        agent = Agent("assistant", config=config, tools=[my_func])
        with pytest.raises(ValueError, match="Unsupported part type"):
            await agent.ask("Call my func")
        assert len(config.calls) == 1

    @pytest.mark.parametrize("parts", [(), (TextInput("a"), TextInput("b"))], ids=["empty", "multiple"])
    async def test_final_result_requires_one_part(
        self, config: testing.TrackingConfig, parts: tuple[TextInput, ...]
    ) -> None:
        @tool
        def my_func() -> ToolResult:
            return ToolResult(*parts, final=True)

        agent = Agent("assistant", config=config, tools=[my_func])
        with pytest.raises(ValueError, match="must have exactly one part"):
            await agent.ask("Call my func")
        assert len(config.calls) == 1


@pytest.mark.asyncio
async def test_unknown_tool_result_is_populated() -> None:
    stream = MemoryStream()
    call = events.ToolCallEvent("missing_tool")
    agent = Agent("assistant", config=testing.TestConfig(call, "done"))

    with pytest.raises(ToolNotFoundError, match="missing_tool"):
        await agent.ask("Call a tool that does not exist", stream=stream)

    [not_found] = await stream.history.where(events.ToolNotFoundEvent).all()
    assert not_found.parent_id == call.id
    [part] = not_found.result.parts
    assert isinstance(part, TextInput)
    assert "missing_tool" in part.content


@pytest.mark.asyncio
async def test_subagent_tool_surfaces_failure_to_caller() -> None:
    @tool
    async def explode() -> str:
        raise RuntimeError("boom")

    worker = Agent("worker", config=testing.TestConfig(events.ToolCallEvent("explode")), tools=[explode])
    delegate = subagent_tool(worker, description="do work", name="delegate")
    call = events.ToolCallEvent("delegate", arguments='{"objective":"solve it"}')
    config = testing.TrackingConfig(testing.TestConfig(call, "done"))
    parent = Agent("parent", config=config, tools=[delegate])

    reply = await parent.ask("Delegate the task")

    assert reply.body == "done"
    _, follow_up = config.calls
    expected = ToolResult(
        "Sub-task 'worker' failed: boom", metadata={"ag2.subagent.name": "worker", "ag2.subagent.status": "failed"}
    )
    assert follow_up.messages[-1] == ToolResultsEvent([events.ToolResultEvent.from_call(call, expected)])


@pytest.mark.asyncio
async def test_execute_tools_isolates_a_failing_tool() -> None:
    @tool
    def good_tool() -> str:
        return "all good"

    @tool
    def bad_tool() -> str:
        raise RuntimeError("tool exploded")

    good = events.ToolCallEvent("good_tool")
    bad = events.ToolCallEvent("bad_tool")
    stream = MemoryStream()
    agent = Agent("assistant", config=testing.TestConfig([good, bad]), tools=[good_tool, bad_tool])

    # TestConfig re-raises the error on the next model call, after the batch settles.
    with pytest.raises(RuntimeError, match="tool exploded"):
        await agent.ask("Call both tools", stream=stream)

    [batch] = await stream.history.where(ToolResultsEvent).all()
    success, failure = batch.results
    assert success == events.ToolResultEvent.from_call(good, "all good")
    assert isinstance(failure, events.ToolErrorEvent)
    assert failure == events.ToolErrorEvent.from_call(bad, RuntimeError("tool exploded"))
    [part] = failure.result.parts
    assert isinstance(part, TextInput)
    assert "tool exploded" in part.content


@pytest.mark.asyncio
@pytest.mark.parametrize("amount", [100, 250], ids=["at-limit", "over-limit"])
async def test_execute_tools_isolates_a_call_a_middleware_guard_rejects(amount: int) -> None:
    class RefundNotAuthorizedError(Exception):
        """Raised by the guard when a refund exceeds the auto-approval limit."""

    issued: list[tuple[str, float]] = []

    async def refund_authority(
        call_next: ToolExecution, event: events.ToolCallEvent, context: Context
    ) -> ToolResultType:
        if event.serialized_arguments["amount_usd"] > 100:
            raise RefundNotAuthorizedError("Refund exceeds the $100 auto-approval limit")
        return await call_next(event, context)

    @tool
    def lookup_order(order_id: str) -> str:
        return f"Order {order_id}: total $250.00"

    @tool(middleware=[refund_authority])
    def issue_refund(order_id: str, amount_usd: float) -> str:
        issued.append((order_id, amount_usd))
        return f"Refund of ${amount_usd:.2f} issued for order {order_id}."

    lookup = events.ToolCallEvent("lookup_order", arguments='{"order_id":"A-4471"}')
    refund = events.ToolCallEvent("issue_refund", arguments=json.dumps({"order_id": "A-4471", "amount_usd": amount}))
    config = testing.TrackingConfig(testing.TestConfig([lookup, refund], "done"))
    stream = MemoryStream()
    agent = Agent("assistant", config=config, tools=[lookup_order, issue_refund])

    reply = await agent.ask(f"Refund order A-4471 for ${amount}", stream=stream)

    assert reply.body == "done"
    [batch] = await stream.history.where(ToolResultsEvent).all()
    _, follow_up = config.calls
    assert follow_up.messages[-1] == batch
    order, outcome = batch.results
    assert order == events.ToolResultEvent.from_call(lookup, "Order A-4471: total $250.00")
    if amount == 100:
        assert issued == [("A-4471", 100)]
        assert outcome == events.ToolResultEvent.from_call(refund, "Refund of $100.00 issued for order A-4471.")
    else:
        assert issued == []
        assert isinstance(outcome, events.ToolErrorEvent)
        assert outcome == events.ToolErrorEvent.from_call(
            refund, RefundNotAuthorizedError("Refund exceeds the $100 auto-approval limit")
        )
        [part] = outcome.result.parts
        assert isinstance(part, TextInput)
        assert "exceeds the $100 auto-approval limit" in part.content


@pytest.mark.asyncio
@pytest.mark.parametrize("persist_all", [False, True])
@pytest.mark.parametrize("reducer", [None, "window", "limiter"])
@pytest.mark.parametrize("queued_input", [False, True])
async def test_resume_replays_mixed_tool_batch_once_with_both_results(
    persist_all: bool, reducer: str | None, queued_input: bool
) -> None:
    local_calls: list[str | None] = []

    @tool
    def local_tool(context: Context) -> str:
        local_calls.append(context.tool_call_id)
        return "local result"

    client_tool = ClientTool(schema={"function": {"name": "remote_tool", "description": "desc", "parameters": {}}})
    local_call = events.ToolCallEvent(name="local_tool")
    client_call = events.ToolCallEvent(name="remote_tool")
    stream = MemoryStream(persist_all=persist_all)
    initial_config = testing.TrackingConfig(testing.TestConfig([local_call, client_call]))
    agent = Agent("", config=initial_config, tools=[local_tool, client_tool])

    reply = await agent.ask("Call both tools", stream=stream)

    assert len(initial_config.calls) == 1
    assert not events.is_conversational(reply.response)
    assert isinstance(reply.response, events.ClientToolHandoff)
    assert reply.response.tool_calls == events.ToolCallsEvent([client_call])
    local_results = ToolResultsEvent([events.ToolResultEvent.from_call(local_call, "local result")])
    client_results = ToolResultsEvent([events.ToolResultEvent.from_call(client_call, "remote result")])
    history = list(await stream.history.get_events())
    assert [event for event in history if isinstance(event, ToolResultsEvent)] == [local_results]
    assert [event for event in history if isinstance(event, events.ClientToolHandoff)] == (
        [reply.response] if persist_all else []
    )

    if queued_input:
        stream.enqueue("One more detail")
    resumed_config = testing.TrackingConfig(testing.TestConfig("Both tools answered"))
    middleware: list[Middleware | HistoryLimiter] = []
    if reducer == "window":
        middleware.append(Middleware(AssemblerMiddleware, policies=[SlidingWindowPolicy(max_events=1)]))
    elif reducer == "limiter":
        middleware.append(HistoryLimiter(max_events=1))
    resumed = await agent.resume(*history, client_results, stream=stream, config=resumed_config, middleware=middleware)

    assert resumed.body == "Both tools answered"
    assert local_calls == [local_call.id]
    [model_call] = resumed_config.calls
    expected: list[events.BaseEvent] = [
        events.ModelResponse(tool_calls=events.ToolCallsEvent([local_call, client_call])),
        local_results,
        client_results,
    ]
    if queued_input:
        [drained] = [event for event in model_call.messages if isinstance(event, events.DrainedModelRequest)]
        assert drained.origin == "service"
        expected.append(events.DrainedModelRequest([TextInput("One more detail")]))
    assert [
        event
        for event in model_call.messages
        if isinstance(event, (events.ModelResponse, ToolResultsEvent, events.DrainedModelRequest))
    ] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("reducer", ["policy", "middleware"])
async def test_token_budget_does_not_restore_oversized_local_result_with_queued_input(reducer: str) -> None:
    @tool
    async def large_local_result(context: Context) -> str:
        context.enqueue("follow-up")
        return "x" * 10_000

    call = events.ToolCallEvent(name="large_local_result")
    model = testing.TrackingConfig(testing.TestConfig(call, "Done."))
    agent = Agent("", config=model, tools=[large_local_result])
    limiter = (
        Middleware(AssemblerMiddleware, policies=[TokenBudgetPolicy(max_tokens=32)])
        if reducer == "policy"
        else TokenLimiter(max_tokens=32)
    )

    reply = await agent.ask("Call the tool", middleware=[limiter])

    assert reply.body == "Done."
    _, final = model.calls
    assert final.messages[-1] == events.DrainedModelRequest([TextInput("follow-up")])
    assert not any(
        isinstance(event, (events.ModelResponse, events.ToolResultEvent, ToolResultsEvent)) for event in final.messages
    )


@pytest.mark.asyncio
async def test_execute_tools_propagates_cancellation() -> None:
    @tool
    async def cancel_tool() -> str:
        raise asyncio.CancelledError

    stream = MemoryStream()
    call = events.ToolCallEvent("cancel_tool")
    config = testing.TrackingConfig(testing.TestConfig(call))
    agent = Agent("assistant", config=config, tools=[cancel_tool])
    with pytest.raises(asyncio.CancelledError):
        await agent.ask("Trigger cancellation", stream=stream)

    assert len(config.calls) == 1
    assert await stream.history.where(events.ToolErrorEvent).all() == []
    assert await stream.history.where(ToolResultsEvent).all() == [
        ToolResultsEvent([events.ToolResultEvent.from_call(call, "The turn was cancelled before this tool finished.")])
    ]
