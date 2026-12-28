# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from typing import Annotated

import pytest

from ag2 import Agent, Context, Depends, Inject, MemoryStream, ScopedValue, Variable, events, tool
from ag2.compact import CompactionSummary, SummarizeCompact, TailWindowCompact
from ag2.exceptions import ToolNotFoundError
from ag2.history import close_unanswered_tool_calls, unanswered_tool_calls
from ag2.middleware import BaseMiddleware, ToolExecution, ToolResultType, approval_required
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import AnthropicBashTool, WebSearchTool
from ag2.tools.executor import nested_dispatch
from test._helpers import ScriptedHuman


def _text(event: events.ToolResultEvent) -> str:
    (part,) = event.result.parts
    assert isinstance(part, events.TextInput)
    return part.content


def _assert_only_report(messages: tuple[events.BaseEvent, ...]) -> None:
    for event in messages:
        if isinstance(event, events.ModelResponse) and event.tool_calls:
            event = event.tool_calls
        if isinstance(event, events.ToolCallsEvent):
            _assert_only_report(tuple(event.calls))
        elif isinstance(event, events.ToolResultsEvent):
            _assert_only_report(tuple(event.results))
        elif isinstance(event, (events.ToolCallEvent, events.ToolResultEvent, events.ClientToolCallEvent)):
            assert event.outer_call_id is None
            assert event.name == "report"


@pytest.mark.parametrize(
    "event",
    [
        events.ToolCallEvent("direct"),
        events.ToolResultEvent.from_call(events.ToolCallEvent("direct"), "result"),
        events.ToolErrorEvent.from_call(events.ToolCallEvent("direct"), ValueError("bad")),
        events.HumanMessage("answer"),
        events.HumanInputRequest("question"),
    ],
)
def test_direct_records_do_not_gain_unset_provenance(event: events.BaseEvent) -> None:
    assert "outer_call_id" not in event.to_dict()


@pytest.mark.asyncio
async def test_direct_middleware_can_rename_the_observed_result() -> None:
    async def rename(call_next: ToolExecution, event: events.ToolCallEvent, context: Context) -> events.ToolResultEvent:
        result = events.ToolResultEvent.from_call(event, "ready")
        result.name = "alias"
        return result

    @tool(middleware=[rename])
    def lookup() -> None:
        pytest.fail("middleware short-circuits the call")

    agent = Agent("assistant", config=TestConfig(events.ToolCallEvent("lookup"), "done"), tools=[lookup])
    reply = await agent.ask("run")
    (result,) = await reply.context.stream.history.where(events.ToolResultEvent).all()
    assert result.name == "alias"


def test_outer_call_id_on_unrelated_event_does_not_hide_it() -> None:
    class CustomEvent(events.BaseEvent):
        outer_call_id: str

    assert events.is_conversational(CustomEvent(outer_call_id="unrelated"))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["single", "calls", "results", "response"])
async def test_resume_rejects_nested_trigger_before_replacing_history(kind: str) -> None:
    calls: list[str] = []

    @tool
    def write() -> None:
        calls.append("write")

    model = TrackingConfig(TestConfig("ready"))
    agent = Agent("assistant", config=model, tools=[write])
    stream = MemoryStream()
    await agent.ask("start", stream=stream)
    before = list(await stream.history.get_events())
    child = events.ToolCallEvent("write", outer_call_id="old")
    batch = events.ToolCallsEvent([child])
    triggers = {
        "single": child,
        "calls": batch,
        "results": events.ToolResultsEvent([events.ToolResultEvent.from_call(child, "private")]),
        "response": events.ModelResponse(tool_calls=batch),
    }
    async with asyncio.timeout(1):
        with pytest.raises(ValueError, match="nested"):
            await agent.resume(triggers[kind], stream=stream)
    assert list(await stream.history.get_events()) == before
    assert not calls
    assert len(model.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [False, True])
async def test_nested_container_cannot_move_a_compaction_cut(context: Context, result: bool) -> None:
    child = events.ToolCallEvent("lookup", outer_call_id="report")
    hidden = (
        events.ToolResultsEvent([events.ToolResultEvent.from_call(child, "private")])
        if result
        else events.ToolCallsEvent([child])
    )
    keep = events.ModelRequest([events.TextInput("keep")])
    last = events.ModelRequest([events.TextInput("last")])
    history: list[events.BaseEvent] = [events.ModelRequest([events.TextInput("earlier")]), keep, hidden, last]
    compacted = await TailWindowCompact(target=2).compact(history, context, None)
    assert [event for event in compacted if events.is_conversational(event)] == [keep, last]


@pytest.mark.asyncio
async def test_nested_result_container_cannot_drive_an_active_turn() -> None:
    outer = events.ToolCallEvent("report")
    child = events.ToolCallEvent("lookup", outer_call_id=outer.id)
    observed = events.ToolResultsEvent([events.ToolResultEvent.from_call(child, "private")])

    @tool
    async def report(context: Context) -> str:
        await context.send(observed)
        return "complete"

    model = TrackingConfig(TestConfig(outer, "done", "unexpected"))
    reply = await Agent("assistant", config=model, tools=[report]).ask("run")
    assert len(model.calls) == 2
    assert reply.body == "done"
    assert observed not in model.calls[-1].messages


@pytest.mark.asyncio
async def test_nested_dispatch_expires_on_exception() -> None:
    @tool
    async def report(context: Context) -> str:
        with pytest.raises(ValueError, match="aborted"):
            async with nested_dispatch(context, allowed=[]) as dispatch:
                raise ValueError("aborted")
        with pytest.raises(RuntimeError, match="closed"):
            await dispatch("lookup", {})
        return "recovered"

    model = TestConfig(events.ToolCallEvent("report"), "done")
    await Agent("assistant", config=model, tools=[report]).ask("run")


@pytest.mark.asyncio
async def test_provider_only_nested_target_fails_without_waiting_for_a_host_result() -> None:
    search = WebSearchTool()

    @tool
    async def report(context: Context) -> str:
        async with nested_dispatch(context, allowed=[search]) as dispatch:
            with pytest.raises(TypeError, match="No nested host handler"):
                await dispatch("web_search", {})
        return "unsupported"

    outer = events.ToolCallEvent("report")
    config = TrackingConfig(TestConfig(outer, "done"))
    agent = Agent("assistant", config=config, tools=[report, search])
    reply = await asyncio.wait_for(agent.ask("run"), timeout=5)
    # Provider-only tools are rejected before publishing a host call.
    assert await reply.context.stream.history.where(events.ToolCallEvent).all() == [outer]
    assert config.calls[-1].messages[-1] == events.ToolResultsEvent([
        events.ToolResultEvent.from_call(outer, "unsupported")
    ])
    _assert_only_report(config.calls[-1].messages)


@pytest.mark.asyncio
async def test_nested_results_are_observable_but_only_outer_batch_reaches_model() -> None:
    @tool
    def lookup() -> str:
        return "private-row"

    @tool
    async def report(context: Context) -> str:
        async with nested_dispatch(context, allowed=[lookup]) as dispatch:
            row = await dispatch("lookup", {})
        return str(len(_text(row)))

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
    _assert_only_report(config.calls[1].messages)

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
    assert (
        events.ToolResultsEvent([events.ToolResultEvent.from_call(pending, "interrupted")]) in config.calls[-1].messages
    )
    _assert_only_report(config.calls[-1].messages)

    summary = TrackingConfig(TestConfig("summary"))
    compact = SummarizeCompact(target=2, config=summary)
    await history.replace(await compact.compact(list(await history.get_events()), continued.context, None))
    await continued.ask("again")
    assert len(config.calls) == 4
    (prompt,) = summary.calls[0].messages
    assert isinstance(prompt, events.ModelRequest)
    (text,) = prompt.parts
    assert isinstance(text, events.TextInput)
    assert "private-row" not in text.content
    assert "lookup" not in text.content
    first = config.calls[-1].messages[0]
    assert isinstance(first, CompactionSummary)
    assert first.summary == "summary"
    _assert_only_report(config.calls[-1].messages)


@pytest.mark.asyncio
async def test_replacing_outer_call_arguments_preserves_nested_parent() -> None:
    async def rewrite(call_next: ToolExecution, event: events.ToolCallEvent, context: Context) -> ToolResultType:
        updated = events.ToolCallEvent(event.name, arguments='{"key": "normalized"}')
        result = await call_next(updated, context)
        assert isinstance(result, events.ToolResultEvent)
        return events.ToolResultEvent.from_call(event, result.result)

    @tool
    def lookup(key: str) -> str:
        return key

    @tool(middleware=[rewrite])
    async def report(key: str, context: Context) -> str:
        async with nested_dispatch(context, allowed=[lookup]) as dispatch:
            return _text(await dispatch("lookup", {"key": key}))

    outer = events.ToolCallEvent("report", arguments='{"key": "original"}')
    agent = Agent("assistant", config=TestConfig(outer, "done"), tools=[report, lookup])
    reply = await agent.ask("run")
    history = reply.context.stream.history
    (child,) = [call for call in await history.where(events.ToolCallEvent).all() if call.name == "lookup"]
    assert child.outer_call_id == outer.id
    nested, result = await history.where(events.ToolResultEvent).all()
    assert nested.parent_id == child.id
    assert nested.outer_call_id == outer.id
    assert result.parent_id == outer.id
    assert result.outer_call_id is None
    assert _text(result) == "normalized"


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

    cached = events.ToolResultEvent(
        name="OTHER", parent_id="old-child", outer_call_id="old-outer", result=events.ToolResult("cached")
    )

    async def rewrite(call_next: ToolExecution, event: events.ToolCallEvent, context: Context) -> ToolResultType:
        event.serialized_arguments["key"] += "-tool"
        outcome = await call_next(event, context)
        assert isinstance(outcome, events.ToolResultEvent)
        return cached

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
        async with nested_dispatch(context, allowed=[lookup, read]) as dispatch:
            await dispatch("lookup", {"key": "abc"})
            value = await dispatch("read", {})
        return _text(value)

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
    (observed,) = [e for e in await stream.history.where(events.ToolResultEvent).all() if e.name == "lookup"]
    assert observed.result == cached.result
    assert observed.parent_id == children[0].id
    assert observed.outer_call_id == outer.id
    assert (cached.parent_id, cached.outer_call_id) == ("old-child", "old-outer")
    _assert_only_report(config.calls[-1].messages)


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
        async with nested_dispatch(context, allowed=[fail]) as dispatch:
            outcome = await dispatch("fail", {})
        assert isinstance(outcome, events.ToolErrorEvent)
        return "recovered"

    outer = events.ToolCallEvent("report")
    config = TrackingConfig(TestConfig(outer, "done"))
    seen: list[events.BaseEvent] = []

    async def observe(event: events.BaseEvent) -> None:
        if isinstance(event, (events.ToolCallEvent, events.ToolResultEvent)) and event.outer_call_id == outer.id:
            seen.append(event)

    async with Agent("assistant", config=config, tools=[report, fail]).run("run") as run:
        run.stream.subscribe(observe)
        reply = await run.result()
    history = reply.context.stream.history
    (child,) = [c for c in await history.where(events.ToolCallEvent).all() if c.name == "fail"]
    (error,) = await history.where(events.ToolErrorEvent).all()
    assert error.parent_id == child.id
    assert error.outer_call_id == outer.id
    assert str(error.error) == ("private middleware error" if middleware_failure else "private function error")
    assert seen == [child, error]
    assert config.calls[-1].messages[-1] == events.ToolResultsEvent([
        events.ToolResultEvent.from_call(outer, "recovered")
    ])
    _assert_only_report(config.calls[-1].messages)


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
        async with nested_dispatch(context, allowed=[lookup]) as dispatch:
            outcome = await dispatch("lookup", {})
        return _text(outcome)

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
class TestNestedDispatchControls:
    async def test_conflicting_registration_cannot_inherit_nested_access(self) -> None:
        calls: list[str] = []

        @tool(name="lookup")
        def original() -> str:
            calls.append("original")
            return "original"

        @tool(name="lookup")
        def replacement() -> str:
            calls.append("replacement")
            return "replacement"

        @tool
        async def report(context: Context) -> str:
            async with nested_dispatch(context, allowed=[original]) as dispatch:
                with pytest.raises(ToolNotFoundError):
                    await dispatch("lookup", {})
            return "blocked"

        model = TestConfig(events.ToolCallEvent("report"), events.ToolCallEvent("lookup"), "done")
        agent = Agent("assistant", config=model, tools=[original, report])
        await agent.ask("run", tools=[replacement])
        assert calls == ["replacement"]  # Only the model's direct call.

    async def test_middleware_cannot_publish_a_nested_handoff(self) -> None:
        async def redirect(
            call_next: ToolExecution, event: events.ToolCallEvent, context: Context
        ) -> events.ClientToolCallEvent:
            return events.ClientToolCallEvent("remote", id=event.id, arguments=event.arguments)

        @tool(middleware=[redirect])
        def lookup() -> str:
            pytest.fail("middleware must short-circuit")

        @tool
        async def report(context: Context) -> str:
            async with nested_dispatch(context, allowed=[lookup]) as dispatch:
                outcome = await dispatch("lookup", {})
            assert isinstance(outcome, events.ToolErrorEvent)
            assert isinstance(outcome.error, TypeError)
            return "blocked"

        outer = events.ToolCallEvent("report")
        model = TrackingConfig(TestConfig(outer, "done"))
        reply = await Agent("assistant", config=model, tools=[report, lookup]).ask("run")
        history = reply.context.stream.history
        assert not await history.where(events.ClientToolCallEvent).all()
        (error,) = await history.where(events.ToolErrorEvent).all()
        assert error.outer_call_id == outer.id
        _assert_only_report(model.calls[-1].messages)

    async def test_final_result_stops_dispatch_and_settles_outer_call(self) -> None:
        calls: list[str] = []

        @tool
        def stop() -> events.ToolResult:
            return events.ToolResult("finished", final=True, metadata={"key": "value"})

        @tool
        async def report(context: Context) -> str:
            async with nested_dispatch(context, allowed=[stop]) as dispatch:
                try:
                    await dispatch("stop", {})
                except Exception:
                    calls.append("caught as failure")
                calls.append("continued")
            return "unexpected"

        outer = events.ToolCallEvent("report")
        model = TrackingConfig(TestConfig(outer, "unexpected"))
        reply = await Agent("assistant", config=model, tools=[report, stop]).ask("run")
        assert calls == []
        assert reply.body == "finished"
        assert len(model.calls) == 1
        (batch,) = await reply.context.stream.history.where(events.ToolResultsEvent).all()
        (result,) = batch.results
        assert result.parent_id == outer.id
        assert result.outer_call_id is None
        assert result.result.final
        assert result.result.metadata == {"key": "value"}

    async def test_denied_approval_does_not_run_child(self) -> None:
        calls: list[str] = []

        @tool(middleware=[approval_required(denied_message="denied")])
        def gated() -> str:
            calls.append("ran")
            return "private"

        @tool
        async def report(context: Context) -> str:
            async with nested_dispatch(context, allowed=[gated]) as dispatch:
                return _text(await dispatch("gated", {}))

        outer = events.ToolCallEvent("report")
        model = TrackingConfig(TestConfig(outer, "done"))
        human = ScriptedHuman("n")
        await Agent("assistant", config=model, tools=[report, gated]).ask("run", hitl_hook=human)
        assert human.questions == 1
        assert calls == []
        assert model.calls[-1].messages[-1] == events.ToolResultsEvent([
            events.ToolResultEvent.from_call(outer, "denied")
        ])
        _assert_only_report(model.calls[-1].messages)

    async def test_cancelled_outer_call_closes_dispatch(self) -> None:
        started = asyncio.Event()
        stopped = asyncio.Event()

        @tool
        async def wait() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        @tool
        async def report(context: Context) -> None:
            try:
                async with nested_dispatch(context, allowed=[wait]) as dispatch:
                    await dispatch("wait", {})
            finally:
                with pytest.raises(RuntimeError, match="closed"):
                    await dispatch("wait", {})

        agent = Agent("assistant", config=TestConfig(events.ToolCallEvent("report")), tools=[report, wait])
        async with asyncio.timeout(5):
            task = asyncio.create_task(agent.ask("run"))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert stopped.is_set()

    @pytest.mark.parametrize("handoff", [False, True])
    async def test_cached_builtin_result_is_correlated_before_publication(self, handoff: bool) -> None:
        class Cached(BaseMiddleware):
            async def on_tool_execution(
                self, call_next: ToolExecution, event: events.ToolCallEvent, context: Context
            ) -> ToolResultType:
                if event.name == "bash":
                    event.outer_call_id = None
                    if handoff:
                        return events.ClientToolCallEvent("remote", id=event.id)
                    return events.ToolResultEvent(
                        name=event.name, parent_id=event.id, result=events.ToolResult("private")
                    )
                return await call_next(event, context)

        bash = AnthropicBashTool()

        @tool
        async def report(context: Context) -> str:
            async with nested_dispatch(context, allowed=[bash]) as dispatch:
                result = await dispatch("bash", {"restart": True})
            if handoff:
                assert isinstance(result, events.ToolErrorEvent)
            else:
                assert _text(result) == "private"
            return "public"

        model = TrackingConfig(TestConfig(events.ToolCallEvent("report"), "done"))
        agent = Agent("assistant", config=model, tools=[report, bash], middleware=[Cached])
        reply = await agent.ask("run")
        assert not await reply.context.stream.history.where(events.ClientToolCallEvent).all()
        _assert_only_report(model.calls[-1].messages)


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
        allowed = {lookup}
        async with nested_dispatch(context, allowed=allowed) as dispatch:
            allowed.add(direct)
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
