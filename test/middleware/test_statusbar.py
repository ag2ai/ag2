# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import AsyncGenerator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Annotated

import pytest

from ag2 import Agent, Context, DataInput, Depends, Inject, MemoryStream, TextInput, Variable
from ag2.events import (
    BaseEvent,
    Input,
    ModelRequest,
    ModelResponse,
    StatusObservation,
    ToolCallEvent,
    ToolResultsEvent,
    is_conversational,
)
from ag2.middleware import (
    BaseMiddleware,
    HistoryLimiter,
    LLMCall,
    MiddlewareDescription,
    RetryMiddleware,
    TokenLimiter,
    statusbar_middleware,
)
from ag2.middleware.base import MiddlewareFactory
from ag2.plugin import Plugin
from ag2.testing import Gate, TestConfig, TrackingConfig, Turn
from test.middleware._helpers import advance, supplied_status


def status_parts(event: BaseEvent) -> list[Input]:
    assert isinstance(event, ModelRequest)
    assert event.origin == "service"
    assert not is_conversational(event)
    return event.parts


@statusbar_middleware
def current_status(context: Context) -> TextInput:
    return TextInput(f"step:{context.variables.get('step', 0)}")


def enqueue_update(context: Context) -> str:
    context.enqueue("background update")
    return "queued"


@statusbar_middleware
async def last_input_status(context: Context) -> TextInput:
    request = await context.stream.history.where(ModelRequest).last()
    assert request is not None
    [part] = request.parts
    assert isinstance(part, TextInput)
    return TextInput(f"latest:{part.content}")


@statusbar_middleware
def counting_status(context: Context) -> TextInput:
    count = context.variables.get("status_count", 0) + 1
    context.variables["status_count"] = count
    return TextInput(f"count:{count}")


@statusbar_middleware
def first_status() -> TextInput:
    return TextInput("first")


@statusbar_middleware
def second_status() -> TextInput:
    return TextInput("second")


@pytest.mark.asyncio
class TestDynamicStatus:
    async def test_refreshes_after_tools_without_entering_history(self) -> None:
        config = TrackingConfig(TestConfig(ToolCallEvent("advance"), "done", "continued"))
        agent = Agent("status", config=config, middleware=[current_status], tools=[advance], prompt="static")

        reply = await agent.ask("start")
        await reply.ask("continue")

        assert [call.input_texts for call in config.calls] == [
            ("start", "step:0"),
            ("start", "step:1"),
            ("start", "continue", "step:1"),
        ]
        assert await reply.history.where(ModelRequest).all() == [
            ModelRequest([TextInput("start")]),
            ModelRequest([TextInput("continue")]),
        ]
        assert [call.prompt for call in config.calls] == [("static",)] * 3

    async def test_observes_pending_input_drained_before_next_call(self) -> None:
        config = TrackingConfig(TestConfig(ToolCallEvent("enqueue_update"), "done"))
        agent = Agent("status", config=config, middleware=[last_input_status], tools=[enqueue_update])

        await agent.ask("start")

        assert [call.input_texts for call in config.calls] == [
            ("start", "latest:start"),
            ("start", "background update", "latest:background update"),
        ]

    @pytest.mark.parametrize(
        ("middleware", "plugins"),
        [([second_status], []), ([], [Plugin(middleware=[second_status])])],
        ids=["direct", "plugin"],
    )
    async def test_invocation_scope(self, middleware: list[MiddlewareFactory], plugins: list[Plugin]) -> None:
        config = TrackingConfig(TestConfig("one", "two", "three"))
        agent = Agent("status", config=config, middleware=[first_status])

        reply = await agent.ask("start", middleware=middleware, plugins=plugins)
        reply = await reply.ask("continue")
        await reply.ask("again", middleware=middleware, plugins=plugins)

        assert [call.input_texts for call in config.calls] == [
            ("start", "first", "second"),
            ("start", "continue", "first"),
            ("start", "continue", "again", "first", "second"),
        ]

    async def test_available_to_model_but_not_published_during_run(self) -> None:
        config = TrackingConfig(TestConfig("done"))
        agent = Agent("status", config=config, middleware=[first_status])

        async with agent.run("start") as run:
            with run.stream.join() as events:
                run.start()
                async for event in events:
                    if isinstance(event, ModelRequest):
                        assert TextInput("first") not in event.parts
                    if isinstance(event, ModelResponse):
                        break
            reply = await run.result()

        assert reply.body == "done"
        [call] = config.calls
        assert call.input_texts == ("start", "first")

    @pytest.mark.parametrize(
        ("outside_retry", "tools", "counts"),
        [(True, [ToolCallEvent("advance")], [1, 1, 2]), (False, [], [1, 2])],
        ids=["reuse-until-tool", "refresh-on-retry"],
    )
    async def test_retry_order(self, outside_retry: bool, tools: list[ToolCallEvent], counts: list[int]) -> None:
        retry = RetryMiddleware(max_retries=1, retry_on=(TimeoutError,))
        middleware = [counting_status, retry] if outside_retry else [retry, counting_status]
        config = TrackingConfig(TestConfig(TimeoutError("retry"), *tools, "done"))
        agent = Agent("status", config=config, tools=[advance], middleware=middleware)

        await agent.ask("start")

        assert [call.input_texts for call in config.calls] == [("start", f"count:{n}") for n in counts]

    async def test_concurrent_conversations_have_independent_state(self) -> None:
        gate = Gate()
        config = TrackingConfig(TestConfig(gate, "done"))
        agent = Agent("status", config=config, middleware=[counting_status])

        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(agent.ask("one"))
            tasks.create_task(agent.ask("two"))
            await gate.wait_until_running(2)
            gate.release()

        assert sorted(call.input_texts for call in config.calls) == [("one", "count:1"), ("two", "count:1")]


def source(context: Context, label: Annotated[str, Inject()]) -> str:
    return f"{label}:{context.variables.get('step', 0)}"


def overridden_source(label: Annotated[str, Inject()]) -> str:
    return f"override:{label}"


@statusbar_middleware(persist=False)
async def injected_status(
    context: Context,
    label: Annotated[str, Inject()],
    step: Annotated[int, Variable(default=0)],
    value: Annotated[str, Depends(source)],
) -> Sequence[Input]:
    assert context.dependencies["label"] == label
    return [TextInput(f"{label}:{step}"), DataInput({"value": value})]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("override", "expected"), [(False, ["job:0", "job:1"]), (True, ["override:job"])], ids=["refresh", "override"]
)
async def test_resolves_variables_and_composed_dependencies(override: bool, expected: list[str]) -> None:
    config = TrackingConfig(TestConfig("done") if override else TestConfig(ToolCallEvent("advance"), "done"))
    agent = Agent("status", config=config, middleware=[injected_status], tools=[advance])
    if override:
        agent.dependency_provider.override(source, overridden_source)

    await agent.ask("start", dependencies={"label": "job"})

    assert [status_parts(call.messages[-1]) for call in config.calls] == [
        [TextInput(f"job:{step}"), DataInput({"value": value})] for step, value in enumerate(expected)
    ]


class CallableStatus:
    def __call__(self) -> TextInput:
        return TextInput("instance")

    def __repr__(self) -> str:
        return "secret"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("middleware", "name", "text"),
    [
        (injected_status, "injected_status", "secret:0"),
        (statusbar_middleware(CallableStatus()), "CallableStatus", "instance"),
    ],
)
async def test_description_omits_secrets(middleware: MiddlewareFactory, name: str, text: str) -> None:
    config = TrackingConfig(TestConfig("done"))
    agent = Agent("status", config=config, middleware=[middleware], dependencies={"label": "secret"})

    await agent.ask("start")

    [entry] = agent.middleware
    assert entry.description == MiddlewareDescription(
        kind="statusbar_middleware", config={"persist": False, "callback": f"{__name__}.{name}"}
    )
    [call] = config.calls
    assert call.input_texts == ("start", text)


class MutateStatus(BaseMiddleware):
    async def on_llm_call(self, call_next: LLMCall, events: Sequence[BaseEvent], context: Context) -> ModelResponse:
        for event in events:
            if isinstance(event, ModelRequest) and not is_conversational(event):
                [part] = status_parts(event)
                assert isinstance(part, DataInput) and isinstance(part.data, dict)
                steps = part.data["steps"]
                assert isinstance(steps, list)
                steps.append("downstream")
        return await call_next(events, context)


@pytest.mark.asyncio
@pytest.mark.parametrize("persist", [False, True], ids=["dynamic", "persistent"])
class TestStatusParts:
    @pytest.mark.parametrize("value", ["text", {"text": "value"}, [TextInput("valid"), "invalid"], b"bytes", 12])
    async def test_invalid_result_never_reaches_model_or_history(self, persist: bool, value: object) -> None:
        config = TrackingConfig(TestConfig("unreachable"))
        agent = Agent("status", config=config, middleware=[statusbar_middleware(supplied_status, persist=persist)])
        stream = MemoryStream()

        with pytest.raises(TypeError, match="Input, Sequence"):
            await agent.ask("start", dependencies={"value": value}, stream=stream)

        assert config.calls == []
        assert await stream.history.where(ModelRequest).all() == [ModelRequest([TextInput("start")])]
        assert await stream.history.where(StatusObservation).count() == 0

    async def test_generator_is_rejected_without_consuming_it(self, persist: bool) -> None:
        config = TrackingConfig(TestConfig("unreachable"))
        agent = Agent("status", config=config, middleware=[statusbar_middleware(supplied_status, persist=persist)])
        value = (TextInput(str(i)) for i in range(2))

        with pytest.raises(TypeError, match="Input, Sequence"):
            await agent.ask("start", dependencies={"value": value})

        assert next(value) == TextInput("0")
        assert config.calls == []

    @pytest.mark.parametrize("value", [None, [], ()])
    async def test_empty_result_preserves_input(self, persist: bool, value: Sequence[Input] | None) -> None:
        config = TrackingConfig(TestConfig("done"))
        agent = Agent("status", config=config, middleware=[statusbar_middleware(supplied_status, persist=persist)])

        reply = await agent.ask("start", dependencies={"value": value})

        [call] = config.calls
        assert call.messages == (ModelRequest([TextInput("start")]),)
        assert await reply.history.where(StatusObservation).count() == 0

    async def test_mutating_model_views_cannot_rewrite_source_or_history(self, persist: bool) -> None:
        config = TrackingConfig(TestConfig("one", "two"))
        agent = Agent("status", config=config)
        value = DataInput({"steps": ["queued"]})
        status = statusbar_middleware(supplied_status, persist=persist)

        reply = await agent.ask("start", dependencies={"value": value}, middleware=[status, MutateStatus])
        assert await reply.history.where(ModelRequest).all() == [ModelRequest([TextInput("start")])]
        await reply.ask("continue", middleware=[MutateStatus])

        assert value == DataInput({"steps": ["queued"]})
        retained = await reply.history.where(StatusObservation).all()
        assert [event.parts for event in retained] == ([[value]] if persist else [])
        first, replay = config.calls
        changed = [DataInput({"steps": ["queued", "downstream"]})]
        assert status_parts(first.messages[-1]) == changed
        views = [status_parts(event) for event in replay.messages if not is_conversational(event)]
        assert views == ([changed] if persist else [])

    @pytest.mark.parametrize("limiter", [HistoryLimiter(max_events=3), TokenLimiter(max_tokens=1)])
    async def test_limiter_keeps_the_preceding_tool_round(self, persist: bool, limiter: MiddlewareFactory) -> None:
        config = TrackingConfig(TestConfig(ToolCallEvent("advance"), "done"))
        status = statusbar_middleware(lambda: TextInput("status"), persist=persist)
        agent = Agent("status", config=config, middleware=[status, limiter], tools=[advance])

        await agent.ask("start")

        _, after_tool = config.calls
        assert any(isinstance(event, ToolResultsEvent) for event in after_tool.messages)
        assert after_tool.input_texts[-1] == "status"


@dataclass
class Resource:
    events: list[str] = field(default_factory=list)
    opened: bool = False
    gate: Gate | None = None


async def open_resource(resource: Annotated[Resource, Inject()]) -> AsyncGenerator[Resource]:
    resource.opened = True
    resource.events.append("enter")
    try:
        yield resource
    finally:
        resource.events.append("exit")
        resource.opened = False


@statusbar_middleware
async def resource_status(resource: Annotated[Resource, Depends(open_resource)]) -> TextInput:
    resource.events.append("callback")
    return TextInput("resource ready")


class ObserveAttempt(BaseMiddleware):
    async def on_llm_call(self, call_next: LLMCall, events: Sequence[BaseEvent], context: Context) -> ModelResponse:
        resource: Resource = context.dependencies["resource"]
        assert resource.opened
        resource.events.append("model")
        if resource.gate:
            await resource.gate.pause()
        return await call_next(events, context)


@statusbar_middleware
async def broken_resource_status(resource: Annotated[Resource, Depends(open_resource)]) -> TextInput:
    raise ValueError("callback")


@statusbar_middleware
async def invalid_resource_status(
    resource: Annotated[Resource, Depends(open_resource)], value: Annotated[Input, Inject()]
) -> Input:
    return value


async def broken_dependency(resource: Annotated[Resource, Depends(open_resource)]) -> None:
    raise ValueError("dependency")


@statusbar_middleware
async def broken_dependency_status(value: Annotated[None, Depends(broken_dependency)]) -> None:
    return None


@pytest.mark.asyncio
class TestGeneratorDependency:
    @pytest.mark.parametrize(
        "turns",
        [["done"], [ValueError("provider")], [TimeoutError("retry"), "done"]],
        ids=["success", "failure", "retry"],
    )
    async def test_stays_open_through_all_model_attempts(self, turns: list[Turn]) -> None:
        retry = [RetryMiddleware(max_retries=1, retry_on=(TimeoutError,))] if len(turns) > 1 else []
        agent = Agent("status", config=TestConfig(*turns), middleware=[resource_status, *retry, ObserveAttempt])
        resource = Resource()

        with pytest.raises(ValueError, match="provider") if isinstance(turns[0], ValueError) else nullcontext():
            await agent.ask("start", dependencies={"resource": resource})

        assert resource.events == ["enter", "callback", *(["model"] * len(turns)), "exit"]
        assert not resource.opened

    @pytest.mark.parametrize(
        ("middleware", "error"),
        [
            (broken_resource_status, ValueError),
            (invalid_resource_status, TypeError),
            (broken_dependency_status, ValueError),
        ],
        ids=["callback", "validation", "dependency"],
    )
    async def test_closes_before_model_on_failure(self, middleware: MiddlewareFactory, error: type[Exception]) -> None:
        config = TrackingConfig(TestConfig("unreachable"))
        agent = Agent("status", config=config, middleware=[middleware])
        resource = Resource()

        with pytest.raises(error):
            await agent.ask("start", dependencies={"resource": resource, "value": "invalid"})

        assert resource.events == ["enter", "exit"]
        assert not resource.opened
        assert config.calls == []

    async def test_cancellation_closes_dependency_and_propagates(self) -> None:
        config = TrackingConfig(TestConfig("unreachable"))
        agent = Agent("status", config=config, middleware=[resource_status, ObserveAttempt])
        gate = Gate()
        resource = Resource(gate=gate)
        async with asyncio.TaskGroup() as group:
            task = group.create_task(agent.ask("start", dependencies={"resource": resource}))
            await gate.wait_until_running()
            task.cancel()

        assert task.cancelled() and gate.cancelled
        assert resource.events == ["enter", "callback", "model", "exit"]
        assert not resource.opened
        assert config.calls == []
