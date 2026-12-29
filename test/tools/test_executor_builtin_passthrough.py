# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

from ag2 import Agent, MemoryStream, tool
from ag2.events import BuiltinToolCallEvent, ToolCallEvent, ToolNotFoundEvent, ToolResultEvent, ToolResultsEvent
from ag2.exceptions import ToolNotFoundError
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import WebSearchTool


@pytest.mark.asyncio
class TestToolNotFoundFallback:
    async def test_only_unknown_tool_triggers_not_found(self) -> None:
        @tool
        def known_func() -> str:
            return "ok"

        known = ToolCallEvent("known_func")
        unknown = ToolCallEvent("unknown_func")
        config = TestConfig([known, unknown], "done", raise_tool_errors=False)
        stream = MemoryStream()
        agent = Agent("assistant", config=config, tools=[known_func])

        reply = await agent.ask("Call both tools", stream=stream)

        assert reply.body == "done"
        error = ToolNotFoundEvent.from_call(unknown, ToolNotFoundError("unknown_func"))
        assert await stream.history.where(ToolNotFoundEvent).all() == [error]
        assert await stream.history.where(ToolResultsEvent).all() == [
            ToolResultsEvent([ToolResultEvent.from_call(known, "ok"), error])
        ]

    async def test_unknown_builtin_in_a_local_batch_settles_as_not_found(self) -> None:
        unknown = BuiltinToolCallEvent("unknown")
        config = TrackingConfig(TestConfig([unknown], "done", raise_tool_errors=False))
        agent = Agent("assistant", config=config, tools=[WebSearchTool()])

        async with asyncio.timeout(5):
            await agent.ask("Run the batch")

        _, follow_up = config.calls
        batch = follow_up.messages[-1]
        assert isinstance(batch, ToolResultsEvent)
        [failure] = batch.results
        assert isinstance(failure, ToolNotFoundEvent)
        assert failure.parent_id == unknown.id

    async def test_provider_executed_tool_needs_no_local_result(self) -> None:
        search = BuiltinToolCallEvent("web_search")
        config = TrackingConfig(TestConfig(search, "found it"))
        stream = MemoryStream()
        agent = Agent("assistant", config=config, tools=[WebSearchTool()])

        reply = await agent.ask("Search the web", stream=stream)

        assert reply.body == "found it"
        assert len(config.calls) == 1
        assert await stream.history.where(BuiltinToolCallEvent).all() == [search]
        assert await stream.history.where(ToolResultEvent | ToolResultsEvent).all() == []
