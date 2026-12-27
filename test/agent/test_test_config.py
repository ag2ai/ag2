# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterable

import pytest

from ag2 import Agent, Context, tool
from ag2.events import ModelRequest, ToolCallEvent
from ag2.exceptions import ConfigNotProvidedError, ToolNotFoundError
from ag2.testing import ModelCall, TestConfig, TrackingConfig
from ag2.tools.final import FunctionToolSchema


def broken_tool() -> str:
    raise ValueError("tool failed")


@pytest.mark.asyncio
class TestScriptedTurns:
    async def test_tool_error_is_reraised_by_default(self) -> None:
        agent = Agent("test", config=TestConfig(ToolCallEvent(name="broken_tool"), "done"), tools=[broken_tool])

        with pytest.raises(ValueError, match="tool failed"):
            await agent.ask("Hi!")

    async def test_unknown_tool_is_reported_by_name(self) -> None:
        agent = Agent("test", config=TestConfig(ToolCallEvent(name="missing"), "done"))

        with pytest.raises(ToolNotFoundError, match="Tool `missing` not found"):
            await agent.ask("Hi!")

    async def test_explicit_config_applies_to_one_ask(self) -> None:
        agent = Agent("test")

        reply = await agent.ask("Hi!", config=TestConfig("result"))

        assert reply.body == "result"
        with pytest.raises(ConfigNotProvidedError):
            await agent.ask("Hi again!")

    async def test_each_ask_replays_the_script_by_default(self) -> None:
        agent = Agent("test", config=TestConfig("first", "second"))

        first = await agent.ask("Hi!")
        second = await agent.ask("Hi again!")

        assert [first.body, second.body] == ["first", "first"]

    async def test_persistent_script_continues_across_asks(self) -> None:
        agent = Agent("test", config=TestConfig("first", "second", persistent=True))

        first = await agent.ask("Hi!")
        second = await agent.ask("Hi again!")

        assert [first.body, second.body] == ["first", "second"]


@pytest.mark.asyncio
@pytest.mark.parametrize("iterable_type", ["list", "tuple", "generator"])
async def test_tracking_config_preserves_tools_iterable(iterable_type: str, context: Context) -> None:
    wrapped = TrackingConfig(TestConfig("result"))
    config = TrackingConfig(wrapped)
    agent = Agent("a", config=config)
    schemas = await tool(lambda: "answer", name="answer").schemas(context)
    tools: Iterable[FunctionToolSchema]
    if iterable_type == "list":
        tools = schemas
    elif iterable_type == "tuple":
        tools = tuple(schemas)
    else:
        tools = (schema for schema in schemas)

    request = ModelRequest.ensure_request(["go"])
    await config.create()([request], context=context, tools=tools, response_schema=None, serializer=agent.serializer)

    # ModelCall equality intentionally excludes messages, so check the request separately.
    expected = ModelCall(prompt=(), tools=tuple(schemas), dependencies={}, variables={})
    for tracker in (config, wrapped):
        [call] = tracker.calls
        assert call == expected
        assert call.messages == (request,)
