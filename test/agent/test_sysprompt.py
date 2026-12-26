# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent, Context, MemoryStream
from ag2.events import BaseEvent, ModelRequest
from ag2.testing import TestConfig, TrackingConfig


class CustomEvent(BaseEvent):
    pass


async def dynamic_prompt() -> str:
    return "dynamic"


@pytest.mark.asyncio
class TestSystemPrompt:
    @pytest.mark.parametrize(
        ("prompt", "expected"), [("helpful", ["helpful"]), (["first", "second"], ["first", "second"])]
    )
    async def test_configured_prompt_reaches_context_and_model(
        self, prompt: str | list[str], expected: list[str]
    ) -> None:
        config = TrackingConfig(TestConfig("answer"))
        agent = Agent("test", prompt=prompt, config=config)

        reply = await agent.ask("Hi!")

        [call] = config.calls
        assert call.prompt == tuple(expected)
        assert reply.context.prompt == expected

    async def test_per_call_prompt_replaces_configured_prompt(self) -> None:
        config = TrackingConfig(TestConfig("answer"))
        agent = Agent("test", prompt="default", config=config)

        await agent.ask("Hi!", prompt=["override"])

        [call] = config.calls
        assert call.prompt == ("override",)

    async def test_async_callable_without_arguments(self) -> None:
        config = TrackingConfig(TestConfig("answer"))
        agent = Agent("test", prompt=dynamic_prompt, config=config)

        await agent.ask("Hi!")

        [call] = config.calls
        assert call.prompt == ("dynamic",)

    async def test_decorated_prompt_is_computed_once_and_reused_on_continuation(self) -> None:
        requests: list[BaseEvent] = []
        config = TrackingConfig(TestConfig("first", "second"))
        agent = Agent("test", config=config)

        @agent.prompt
        async def sysprompt(event: BaseEvent, ctx: Context) -> str:
            requests.append(event)
            return "dynamic"

        reply = await agent.ask("Hi!")
        await reply.ask("Next turn")

        assert requests == [ModelRequest.ensure_request(["Hi!"])]
        assert [call.prompt for call in config.calls] == [("dynamic",), ("dynamic",)]

    async def test_sync_prompt_decorator_with_parentheses(self) -> None:
        config = TrackingConfig(TestConfig("answer"))
        agent = Agent("test", config=config)

        @agent.prompt()
        def sysprompt(ctx: Context) -> str:
            return f"Hello {ctx.variables['name']}"

        await agent.ask("Hi!", variables={"name": "Alice"})

        [call] = config.calls
        assert call.prompt == ("Hello Alice",)

    async def test_dynamic_prompt_sees_static_fragments(self) -> None:
        async def sysprompt(event: BaseEvent, ctx: Context) -> str:
            return f"after {','.join(ctx.prompt)}"

        config = TrackingConfig(TestConfig("answer"))
        agent = Agent("test", prompt=("first", sysprompt), config=config)

        await agent.ask("Hi!")

        [call] = config.calls
        assert call.prompt == ("first", "after first")

    async def test_caller_can_change_prompt_between_turns(self) -> None:
        config = TrackingConfig(TestConfig("first", "second"))
        agent = Agent("test", prompt="original", config=config)

        reply = await agent.ask("Hi!")
        reply.context.prompt = ["updated"]
        await reply.ask("Next turn")

        assert [call.prompt for call in config.calls] == [("original",), ("updated",)]

    async def test_subscriber_mutation_reaches_next_model_call(self) -> None:
        config = TrackingConfig(TestConfig(CustomEvent(), "first", "second"))
        agent = Agent("test", prompt="original", config=config)
        stream = MemoryStream()

        @stream.where(CustomEvent).subscribe()
        async def mutate_prompt(event: CustomEvent, ctx: Context) -> None:
            ctx.prompt = ["updated"]

        reply = await agent.ask("Hi!", stream=stream)
        assert reply.context.prompt == ["updated"]
        await reply.ask("Next turn")

        assert [call.prompt for call in config.calls] == [("original",), ("updated",)]
