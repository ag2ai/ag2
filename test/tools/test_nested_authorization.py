# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pickle
from collections.abc import Iterable
from contextlib import AsyncExitStack, ExitStack
from dataclasses import dataclass
from typing import get_type_hints

import pytest

from ag2 import Agent, Context, MemoryStream, events, tool
from ag2.context import ConversationContext
from ag2.exceptions import ToolNotFoundError
from ag2.middleware import BaseMiddleware, ToolExecution, ToolResultType, approval_required
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import AnthropicBashTool, SandboxShellTool, Toolkit, WebSearchTool
from ag2.tools.builtin import ToolSearchTool
from ag2.tools.executor import nested_dispatch
from ag2.tools.subagents import background_agent_tool
from ag2.tools.types import ClientTool, Tool, ToolSchema


@pytest.mark.asyncio
@pytest.mark.parametrize("duplicate", ["same_tool", "losing_client"])
async def test_nested_lookup_still_runs_the_local_tool_once(duplicate: str) -> None:
    calls: list[str] = []

    @tool
    def lookup() -> str:
        calls.append("local")
        return "found"

    @tool
    async def report(context: Context) -> events.ToolResult:
        async with nested_dispatch(context, allowed=[lookup]) as dispatch:
            return (await dispatch("lookup", {})).result

    other = lookup if duplicate == "same_tool" else ClientTool({"function": {"name": "lookup"}})
    outer = events.ToolCallEvent("report")
    model = TrackingConfig(TestConfig(outer, "done"))
    await Agent("assistant", config=model, tools=[report, lookup, other]).ask("run")

    assert calls == ["local"]
    assert model.calls[-1].messages[-1] == events.ToolResultsEvent([events.ToolResultEvent.from_call(outer, "found")])


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["explicit", "toolkit", "member"])
async def test_only_the_selected_registration_grants_access_across_a_policy_override(policy: str) -> None:
    calls: list[str] = []

    async def restrict(call_next: ToolExecution, event: events.ToolCallEvent, context: Context) -> ToolResultType:
        calls.append("restricted")
        return await call_next(event, context)

    @tool
    def lookup() -> str:
        calls.append("lookup")
        return "ok"

    if policy == "explicit":
        selected: Tool = lookup.with_middleware(restrict)
        grant = selected
    else:
        selected = Toolkit(lookup, middleware=[restrict])
        grant = selected.tools[0] if policy == "member" else selected

    @tool
    async def report(context: Context) -> str:
        async with nested_dispatch(context, allowed=[lookup]) as dispatch:
            with pytest.raises(ToolNotFoundError):
                await dispatch("lookup", {})
        async with nested_dispatch(context, allowed=[grant]) as dispatch:
            await dispatch("lookup", {})
        return "public"

    model = TestConfig(events.ToolCallEvent("report"), "done")
    await Agent("assistant", config=model, tools=[report, lookup, selected]).ask("run")
    assert calls == ["restricted", "lookup"]


@pytest.mark.asyncio
async def test_guarded_delegate_does_not_authorize_an_unguarded_override() -> None:
    worker = TrackingConfig(TestConfig("private"))
    delegate = Agent("worker", config=worker).as_tool(description="Research")
    guarded = Toolkit(delegate, middleware=[approval_required()])

    @tool
    async def report(context: Context) -> None:
        async with nested_dispatch(context, allowed=guarded.tools) as dispatch:
            with pytest.raises(ToolNotFoundError):
                await dispatch(delegate.name, {"objective": "job"})

    model = TestConfig(events.ToolCallEvent("report"), "done")
    await Agent("assistant", config=model, tools=[report, guarded, delegate]).ask("run")
    assert not worker.calls


@pytest.mark.asyncio
async def test_wrapped_function_keeps_its_registration_and_middleware() -> None:
    calls: list[str] = []

    async def cached(call_next: ToolExecution, event: events.ToolCallEvent, context: Context) -> ToolResultType:
        calls.append(event.name)
        return events.ToolResultEvent.from_call(event, "cached")

    shell = SandboxShellTool(middleware=[cached])

    @tool
    async def report(context: Context) -> str:
        async with nested_dispatch(context, allowed=[shell]) as dispatch:
            await dispatch(shell.name, {})
        return "public"

    model = TestConfig(events.ToolCallEvent("report"), "done")
    await Agent("assistant", config=model, tools=[report, shell]).ask("run")
    assert calls == [shell.name]


async def _assert_refused_before_dispatch(*targets: Tool, arguments: dict[str, object]) -> None:
    name = targets[0].name

    @tool
    async def report(context: Context) -> str:
        async with nested_dispatch(context, allowed=targets) as dispatch:
            try:
                await dispatch(name, arguments)
            except (ToolNotFoundError, TypeError):
                return "blocked"
        return "unexpectedly dispatched"

    outer = events.ToolCallEvent("report")
    model = TrackingConfig(TestConfig(outer, "done"))
    reply = await Agent("assistant", config=model, tools=[report, *targets]).ask("run")

    history = reply.context.stream.history
    expected = events.ToolResultEvent.from_call(outer, "blocked")
    assert await history.where(events.ToolCallEvent).all() == [outer]
    assert await history.where(events.ToolResultEvent).all() == [expected]
    assert model.calls[-1].messages[-1] == events.ToolResultsEvent([expected])


@pytest.mark.asyncio
async def test_repeated_bash_handlers_are_ambiguous() -> None:
    await _assert_refused_before_dispatch(AnthropicBashTool(), AnthropicBashTool(), arguments={"restart": True})


@pytest.mark.asyncio
async def test_custom_handler_cannot_publish_an_untagged_result() -> None:
    @dataclass(frozen=True)
    class UntaggedTool(Tool):
        name = "lookup"

        async def schemas(self, context: Context) -> list[ToolSchema]:
            return [ToolSchema(self.name)]

        def register(
            self, stack: ExitStack | AsyncExitStack, context: Context, *, middleware: Iterable[BaseMiddleware] = ()
        ) -> None:
            stack.enter_context(context.stream.where(events.ToolCallEvent.name == self.name).sub_scope(self.execute))

        async def execute(self, event: events.ToolCallEvent, context: Context) -> None:
            await context.send(
                events.ToolResultEvent(parent_id=event.id, name=self.name, result=events.ToolResult("private"))
            )

    await _assert_refused_before_dispatch(UntaggedTool(), arguments={})


@pytest.mark.asyncio
async def test_registered_client_cannot_be_a_nested_target() -> None:
    await _assert_refused_before_dispatch(ClientTool({"function": {"name": "client"}}), arguments={})


@pytest.mark.asyncio
async def test_nested_background_tool_cannot_start_delegation() -> None:
    worker = TrackingConfig(TestConfig("private"))
    delegate = background_agent_tool(Agent("worker", config=worker), description="Run in background")
    await _assert_refused_before_dispatch(delegate, arguments={"objective": "find records"})
    assert not worker.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_call", [False, True])
async def test_interrupter_cannot_redirect_an_authorized_call(replace_call: bool) -> None:
    calls: list[str] = []
    stream = MemoryStream()

    @tool
    def lookup() -> None:
        calls.append("lookup")

    @tool
    def other() -> str:
        calls.append("other")
        return "private-result"

    @tool
    async def report(context: Context) -> str:
        async with nested_dispatch(context, allowed=[lookup]) as dispatch:
            outcome = await dispatch("lookup", {})
        return "blocked" if isinstance(outcome, events.ToolErrorEvent) else "unexpected"

    async def redirect(event: events.ToolCallEvent) -> events.ToolCallEvent:
        if replace_call:
            return events.ToolCallEvent("other", id=event.id)
        event.name = "other"
        return event

    stream.where(events.ToolCallEvent.name == "lookup").subscribe(redirect, interrupt=True)
    outer = events.ToolCallEvent("report")
    model = TrackingConfig(TestConfig(outer, "done"))
    await Agent("assistant", config=model, tools=[lookup, other, report]).ask("run", stream=stream)
    assert calls == []
    assert await stream.history.where(events.ToolCallEvent).all() == [outer]
    assert model.calls[-1].messages[-1] == events.ToolResultsEvent([events.ToolResultEvent.from_call(outer, "blocked")])


@pytest.mark.asyncio
@pytest.mark.parametrize("grant", ["member", "inner", "composite", "deferred"])
async def test_toolkit_grants_follow_configured_members(grant: str) -> None:
    @tool
    def lookup() -> str:
        return "ok"

    inner = Toolkit(lookup)
    composite = ToolSearchTool(lookup) if grant == "deferred" else Toolkit(inner) | Toolkit()
    target = {"member": lookup, "inner": inner, "composite": composite, "deferred": lookup}[grant]

    @tool
    async def report(context: Context) -> events.ToolResult:
        async with nested_dispatch(context, allowed=[target]) as dispatch:
            return (await dispatch("lookup", {})).result

    outer = events.ToolCallEvent("report")
    model = TrackingConfig(TestConfig(outer, "done"))
    await Agent("assistant", config=model, tools=[composite, report]).ask("run")
    assert model.calls[-1].messages[-1] == events.ToolResultsEvent([events.ToolResultEvent.from_call(outer, "ok")])


def test_context_annotations_resolve_at_runtime() -> None:
    assert get_type_hints(ConversationContext)["tool_call_id"] == str | None


@pytest.mark.asyncio
@pytest.mark.parametrize("middleware_context", [False, True])
async def test_expired_tool_context_cannot_reach_a_new_handler_on_the_same_stream(middleware_context: bool) -> None:
    saved: list[Context] = []
    calls: list[str] = []

    @tool
    async def capture(context: Context) -> None:
        if middleware_context:
            async with nested_dispatch(context, allowed=[original]) as dispatch:
                await dispatch("lookup", {})
        else:
            saved.append(context)

    async def remember(call_next: ToolExecution, event: events.ToolCallEvent, context: Context) -> ToolResultType:
        saved.append(context)
        return await call_next(event, context)

    @tool(name="lookup", middleware=[remember])
    def original() -> str:
        return "old"

    @tool(name="lookup")
    def replacement() -> str:
        calls.append("replacement")
        return "new"

    @tool
    async def reuse() -> str:
        try:
            async with nested_dispatch(saved[0], allowed=[original]) as dispatch:
                await dispatch("lookup", {})
        except RuntimeError:
            return "expired"
        return "unexpectedly dispatched"

    stream = MemoryStream()
    agent = Agent("assistant", config=TestConfig(events.ToolCallEvent("capture"), "done"))
    await agent.ask("first", stream=stream, tools=[capture, original])
    outer = events.ToolCallEvent("reuse")
    model = TrackingConfig(TestConfig(outer, "done"))
    await agent.ask("second", stream=stream, tools=[reuse, replacement], config=model)

    assert calls == []
    assert model.calls[-1].messages[-1] == events.ToolResultsEvent([events.ToolResultEvent.from_call(outer, "expired")])


@pytest.mark.asyncio
async def test_toolkit_with_builtin_survives_pickle_roundtrip(context: Context) -> None:
    toolkit = Toolkit(WebSearchTool())
    restored = pickle.loads(pickle.dumps(toolkit))
    assert await restored.schemas(context) == await toolkit.schemas(context)
