# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from typing import Annotated

import pytest

from ag2 import Agent, Context, Depends, Inject, ScopedValue, Variable, events, tool
from ag2.compact import SummarizeCompact, TailWindowCompact
from ag2.exceptions import ToolNotFoundError
from ag2.history import close_unanswered_tool_calls, unanswered_tool_calls
from ag2.middleware import BaseMiddleware, ToolExecution, ToolResultType
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.executor import nested_dispatch


@pytest.mark.asyncio
async def test_nested_results_are_observable_but_only_outer_batch_reaches_model() -> None:
    @tool
    def lookup() -> str:
        return "private-row"

    @tool
    async def report(context: Context) -> str:
        with nested_dispatch(context, allowed={"lookup"}) as dispatch:
            row = await dispatch("lookup", {})
        (part,) = row.result.parts
        assert isinstance(part, events.TextInput)
        return str(len(part.content))

    outer = events.ToolCallEvent("report")
    config = TrackingConfig(TestConfig(outer, "done", "continued", "after compaction"))
    agent = Agent("assistant", config=config, tools=[report, lookup])
    seen: list[events.BaseEvent] = []

    async def capture(event: events.BaseEvent) -> None:
        seen.append(event)

    async with agent.run("report") as run:
        run.stream.subscribe(capture)
        reply = await run.result()

    assert reply.body == "done"
    calls = [e for e in seen if isinstance(e, events.ToolCallEvent)]
    assert sorted(c.name for c in calls) == ["lookup", "report"]
    (child,) = [c for c in calls if c.name == "lookup"]
    assert child.outer_call_id == outer.id
    assert child.id != outer.id
    (result,) = [e for e in seen if isinstance(e, events.ToolResultEvent) and e.parent_id == child.id]
    assert result.result == events.ToolResult("private-row")
    assert result.outer_call_id == outer.id
    assert len(config.calls) == 2
    assert config.calls[1].messages[-1] == events.ToolResultsEvent([events.ToolResultEvent.from_call(outer, "11")])
    assert "private-row" not in repr(config.calls[1].messages)
    assert child.id not in repr(config.calls[1].messages)

    # Keeping a complete outer round must not mistake child events for
    # orphaned provider calls and prune the whole exchange.
    history = reply.context.stream.history
    previous = events.ModelRequest([events.TextInput("earlier")])
    recent = await TailWindowCompact(target=7).compact([previous, *await history.get_events()], reply.context, None)
    assert previous not in recent
    assert config.calls[1].messages[-1] in recent

    # An interrupted later model turn can reuse an observed host ID. The
    # nested result must never settle that provider call during repair.
    pending = events.ToolCallEvent("report", id=child.id)
    await history.append(events.ModelResponse(tool_calls=events.ToolCallsEvent([pending])), reply.context)
    assert unanswered_tool_calls(list(await history.get_events())) == {pending.id}
    assert await close_unanswered_tool_calls(history, result="interrupted") == 1
    continued = await reply.ask("continue")
    assert "interrupted" in repr(config.calls[-1].messages)
    assert "private-row" not in repr(config.calls[-1].messages)

    summary = TrackingConfig(TestConfig("summary"))
    compact = SummarizeCompact(target=2, config=summary)
    await history.replace(await compact.compact(list(await history.get_events()), continued.context, None))
    await continued.ask("again")
    assert len(config.calls) == 4
    assert "private-row" not in repr(summary.calls[0].messages)
    assert "summary" in repr(config.calls[-1].messages)
    assert "private-row" not in repr(config.calls[-1].messages)


@pytest.mark.asyncio
async def test_nested_calls_use_turn_handlers_middleware_and_live_bindings() -> None:
    seen: list[tuple[object, ...]] = []
    connection = object()

    def default_tenant() -> str:
        return "default"

    def current_tenant() -> str:
        return "tenant"

    class Rewrite(BaseMiddleware):
        async def on_tool_execution(
            self, call_next: ToolExecution, event: events.ToolCallEvent, context: Context
        ) -> ToolResultType:
            if event.name == "lookup":
                event.serialized_arguments["key"] += "-agent"
            return await call_next(event, context)

    async def rewrite(call_next: ToolExecution, event: events.ToolCallEvent, context: Context) -> ToolResultType:
        event.serialized_arguments["key"] += "-tool"
        outcome = await call_next(event, context)
        assert isinstance(outcome, events.ToolResultEvent)
        # Middleware can replace the result without using from_call.
        return events.ToolResultEvent(name=event.name, parent_id=event.id, result=outcome.result)

    @tool(middleware=[rewrite])
    def lookup(
        key: str, context: Context, db: Annotated[object, Inject()], tenant: Annotated[str, Depends(default_tenant)]
    ) -> str:
        seen.append((context.stream, context.tool_call_id, db, tenant, key))
        context.variables["last"] = key
        return "private-result"

    @tool
    async def read(last: Annotated[str, Variable()], context: Context) -> str:
        seen.append((context.stream, context.tool_call_id, last))
        return last

    @tool
    async def report(context: Context) -> str:
        with nested_dispatch(context, allowed={"lookup", "read"}) as dispatch:
            await dispatch("lookup", {"key": "abc"})
            value = await dispatch("read", {})
        (part,) = value.result.parts
        assert isinstance(part, events.TextInput)
        return part.content

    outer = events.ToolCallEvent("report")
    config = TrackingConfig(TestConfig(outer, "done"))
    agent = Agent("assistant", config=config, tools=[report], middleware=[Rewrite])
    agent.dependency_provider.override(default_tenant, current_tenant)
    reply = await agent.ask(
        "run", tools=[lookup, read], dependencies={"db": connection}, variables={"last": ScopedValue("old", "shared")}
    )
    stream = reply.context.stream
    children = [c for c in await stream.history.where(events.ToolCallEvent).all() if c.outer_call_id == outer.id]
    assert len({outer.id, *(c.id for c in children)}) == 3
    assert seen == [
        (stream, children[0].id, connection, "tenant", "abc-agent-tool"),
        (stream, children[1].id, "abc-agent-tool"),
    ]
    assert config.calls[-1].messages[-1] == events.ToolResultsEvent([
        events.ToolResultEvent.from_call(outer, "abc-agent-tool")
    ])
    assert "private-result" not in repr(config.calls[-1].messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("middleware_failure", [False, True])
async def test_nested_errors_are_correlated_without_failing_the_batch(middleware_failure: bool) -> None:
    async def check(call_next: ToolExecution, event: events.ToolCallEvent, context: Context) -> ToolResultType:
        if middleware_failure:
            raise ValueError("private middleware error")
        return await call_next(event, context)

    @tool(middleware=[check])
    def fail() -> str:
        raise ValueError("private function error")

    @tool
    async def report(context: Context) -> str:
        with nested_dispatch(context, allowed={"fail"}) as dispatch:
            outcome = await dispatch("fail", {})
        assert isinstance(outcome, events.ToolErrorEvent)
        return "recovered"

    outer = events.ToolCallEvent("report")
    config = TrackingConfig(TestConfig(outer, "done"))
    reply = await Agent("assistant", config=config, tools=[report, fail]).ask("run")
    history = reply.context.stream.history
    (child,) = [c for c in await history.where(events.ToolCallEvent).all() if c.name == "fail"]
    (error,) = await history.where(events.ToolErrorEvent).all()
    assert error.parent_id == child.id
    assert error.outer_call_id == outer.id
    assert str(error.error) == ("private middleware error" if middleware_failure else "private function error")
    assert config.calls[-1].messages[-1] == events.ToolResultsEvent([
        events.ToolResultEvent.from_call(outer, "recovered")
    ])
    assert "private" not in repr(config.calls[-1].messages)


@pytest.mark.asyncio
async def test_overlapping_turns_complete_in_reverse_with_isolated_nested_calls() -> None:
    started = asyncio.Event()
    second_done = asyncio.Event()
    completed = []

    @tool
    async def lookup(tenant: Annotated[str, Variable()], db: Annotated[object, Inject()], context: Context) -> str:
        if tenant == "first":
            started.set()
            await second_done.wait()
        else:
            await started.wait()
        completed.append((tenant, db, context.tool_call_id))
        return tenant

    @tool
    async def report(context: Context) -> str:
        with nested_dispatch(context, allowed={"lookup"}) as dispatch:
            outcome = await dispatch("lookup", {})
        (part,) = outcome.result.parts
        assert isinstance(part, events.TextInput)
        return part.content

    agent = Agent("assistant", tools=[lookup, report])
    first_db, second_db = object(), object()
    first_config = TrackingConfig(TestConfig(events.ToolCallEvent("report", id="same"), "done"))
    second_config = TrackingConfig(TestConfig(events.ToolCallEvent("report", id="same"), "done"))

    async def second_turn() -> None:
        await agent.ask("run", config=second_config, dependencies={"db": second_db}, variables={"tenant": "second"})
        second_done.set()

    await asyncio.wait_for(
        asyncio.gather(
            agent.ask("run", config=first_config, dependencies={"db": first_db}, variables={"tenant": "first"}),
            second_turn(),
        ),
        timeout=5,
    )
    assert [(tenant, db) for tenant, db, _ in completed] == [("second", second_db), ("first", first_db)]
    assert len({"same", *(cid for _, _, cid in completed)}) == 3
    for config, value in [(first_config, "first"), (second_config, "second")]:
        assert len(config.calls) == 2
        assert config.calls[-1].messages[-1] == events.ToolResultsEvent([
            events.ToolResultEvent(name="report", parent_id="same", result=events.ToolResult(value))
        ])


@pytest.mark.asyncio
async def test_nested_permission_expires_without_affecting_direct_batch() -> None:
    executed = []

    @tool
    def direct() -> str:
        executed.append("direct")
        return "ok"

    @tool
    def lookup() -> str:
        executed.append("lookup")
        return "private"

    @tool
    async def report(context: Context) -> str:
        allowed = {"lookup"}
        with nested_dispatch(context, allowed=allowed) as dispatch:
            allowed.add("direct")
            with pytest.raises(ToolNotFoundError):
                await dispatch("direct", {})
            await dispatch("lookup", {})
        with pytest.raises(RuntimeError, match="closed"):
            await dispatch("lookup", {})
        return "public"

    outer, sibling = events.ToolCallEvent("report"), events.ToolCallEvent("direct")
    config = TrackingConfig(TestConfig([outer, sibling], "done"))
    await Agent("assistant", config=config, tools=[report, direct, lookup]).ask("run")
    assert sorted(executed) == ["direct", "lookup"]
    assert len(config.calls) == 2
    assert config.calls[-1].messages[-1] == events.ToolResultsEvent([
        events.ToolResultEvent.from_call(outer, "public"),
        events.ToolResultEvent.from_call(sibling, "ok"),
    ])
