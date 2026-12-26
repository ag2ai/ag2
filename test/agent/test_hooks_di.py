# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Annotated

import pytest

from ag2 import Agent, Context, Depends, Inject, MemoryStream
from ag2.events import ModelResponse
from ag2.testing import TestConfig


def greeting(name: Annotated[str, Inject()]) -> str:
    return f"Hello {name}"


def override_greeting() -> str:
    return "Overridden"


@pytest.mark.asyncio
class TestSubscriberInjection:
    @pytest.mark.parametrize("per_call", [False, True])
    async def test_sync_subscriber_receives_event_context_and_dependency(self, per_call: bool) -> None:
        seen: list[tuple[ModelResponse, Context, str]] = []

        def record(event: ModelResponse, ctx: Context, name: Annotated[str, Inject()]) -> None:
            seen.append((event, ctx, name))

        agent = Agent("test", config=TestConfig("result"), dependencies={"name": "agent"})
        stream = MemoryStream()
        stream.where(ModelResponse).subscribe(record)

        reply = await agent.ask("Hi!", stream=stream, dependencies={"name": "caller"} if per_call else None)

        assert seen == [(reply.response, reply.context, "caller" if per_call else "agent")]

    async def test_async_subscriber_does_not_need_an_event_parameter(self) -> None:
        seen: list[tuple[Context, str]] = []

        async def record(ctx: Context, name: Annotated[str, Inject()]) -> None:
            seen.append((ctx, name))

        agent = Agent("test", config=TestConfig("result"))
        stream = MemoryStream()
        stream.where(ModelResponse).subscribe(record)

        reply = await agent.ask("Hi!", stream=stream, dependencies={"name": "Alice"})

        assert seen == [(reply.context, "Alice")]

    @pytest.mark.parametrize("override", [False, True])
    async def test_subscriber_resolves_depends_with_agent_provider(self, override: bool) -> None:
        seen: list[str] = []

        def record(message: Annotated[str, Depends(greeting)]) -> None:
            seen.append(message)

        agent = Agent("test", config=TestConfig("result"))
        if override:
            agent.dependency_provider.override(greeting, override_greeting)
        stream = MemoryStream()
        stream.where(ModelResponse).subscribe(record, sync_to_thread=False)

        await agent.ask("Hi!", stream=stream, dependencies={"name": "Alice"})

        assert seen == ["Overridden" if override else "Hello Alice"]
