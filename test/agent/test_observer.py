# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Annotated

import pytest

from ag2 import Agent, Context, Depends, Inject, Variable, observer, tool
from ag2.events import BaseEvent, ModelMessage, ModelRequest, ModelResponse, ToolCallEvent
from ag2.testing import TestConfig


def greeting(name: Annotated[str, Inject()]) -> str:
    return f"Hello {name}"


@pytest.mark.asyncio
class TestObserverFilters:
    async def test_each_observer_only_receives_its_event_type(self) -> None:
        requests: list[ModelRequest] = []
        responses: list[ModelResponse] = []
        calls: list[ToolCallEvent] = []
        agent = Agent(
            "test",
            config=TestConfig("response"),
            observers=[
                observer(ModelRequest, lambda event: requests.append(event)),
                observer(ModelResponse, lambda event: responses.append(event)),
                observer(ToolCallEvent, lambda event: calls.append(event)),
            ],
        )

        reply = await agent.ask("Hi!")

        assert requests == [ModelRequest.ensure_request(["Hi!"])]
        assert responses == [reply.response]
        assert calls == []

    async def test_inverted_filter_excludes_a_real_tool_call(self) -> None:
        call = ToolCallEvent(name="ping")
        seen: list[BaseEvent] = []
        calls: list[ToolCallEvent] = []
        agent = Agent(
            "test",
            config=TestConfig(call, "done"),
            tools=[tool(lambda: "pong", name="ping")],
            observers=[
                observer(ToolCallEvent, lambda event: calls.append(event)),
                observer(~ToolCallEvent, lambda event: seen.append(event)),
            ],
        )

        reply = await agent.ask("Hi!")

        assert calls == [call]
        assert not any(isinstance(event, ToolCallEvent) for event in seen)
        assert reply.response in seen
        assert ModelRequest.ensure_request(["Hi!"]) in seen

    async def test_unfiltered_decorators_receive_both_requests_and_responses(self) -> None:
        standalone: list[BaseEvent] = []
        attached: list[BaseEvent] = []

        @observer()
        async def track(event: BaseEvent) -> None:
            standalone.append(event)

        agent = Agent("test", config=TestConfig("response"), observers=[track])

        @agent.observer()
        def log(event: BaseEvent) -> None:
            attached.append(event)

        reply = await agent.ask("Hi!")

        for events in (standalone, attached):
            assert ModelRequest.ensure_request(["Hi!"]) in events
            assert reply.response in events

    async def test_agent_decorator_filters_responses(self) -> None:
        responses: list[ModelResponse] = []
        agent = Agent("test", config=TestConfig("response"))

        @agent.observer(ModelResponse)
        def log(event: ModelResponse) -> None:
            responses.append(event)

        reply = await agent.ask("Hi!")

        assert responses == [reply.response]

    async def test_per_call_observer_joins_existing_observer_for_one_turn(self) -> None:
        persistent: list[ModelResponse] = []
        temporary: list[ModelResponse] = []
        agent = Agent(
            "test",
            config=TestConfig("first", "second"),
            observers=[observer(ModelResponse, lambda event: persistent.append(event))],
        )

        first = await agent.ask("Hi!", observers=[observer(ModelResponse, lambda event: temporary.append(event))])
        second = await first.ask("Again")

        assert persistent == [first.response, second.response]
        assert temporary == [first.response]


@pytest.mark.asyncio
async def test_interrupter_edits_text_before_regular_observers_see_it() -> None:
    seen: list[str | None] = []

    @observer(ModelResponse, sync_to_thread=False)
    async def log_response(event: ModelResponse) -> None:
        seen.append(event.content)

    @observer(ModelResponse, interrupt=True)
    def intercept(event: ModelResponse) -> ModelResponse:
        if isinstance(event.message, ModelMessage):
            event.message.content = event.message.content.upper()
        return event

    agent = Agent(
        "test",
        config=TestConfig(ToolCallEvent(name="ping"), "hello"),
        tools=[tool(lambda: "pong", name="ping")],
        observers=[log_response, intercept],
    )
    reply = await agent.ask("Hi!")

    assert seen == [None, "HELLO"]
    assert reply.body == "HELLO"


@pytest.mark.asyncio
class TestObserverInjection:
    async def test_async_observer_receives_the_turn_context(self) -> None:
        seen: list[tuple[ModelResponse, Context]] = []

        @observer(ModelResponse)
        async def track(event: ModelResponse, ctx: Context) -> None:
            seen.append((event, ctx))

        agent = Agent("test", config=TestConfig("response"), observers=[track])
        reply = await agent.ask("Hi!")

        assert seen == [(reply.response, reply.context)]

    async def test_inject_depends_and_variable_resolve_from_their_own_sources(self) -> None:
        seen: list[tuple[str, str, str]] = []

        @observer(ModelResponse)
        def track(
            event: ModelResponse,
            name: Annotated[str, Inject()],
            message: Annotated[str, Depends(greeting)],
            alias: Annotated[str, Variable("name")],
        ) -> None:
            seen.append((name, message, alias))

        agent = Agent("test", config=TestConfig("response"), observers=[track])
        await agent.ask("Hi!", dependencies={"name": "Alice"}, variables={"name": "Bob"})

        assert seen == [("Alice", "Hello Alice", "Bob")]
