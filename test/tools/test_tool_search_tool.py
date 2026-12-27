# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent, Context, tool
from ag2.events import ToolCallEvent, ToolResultEvent
from ag2.exceptions import ToolConflictError
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.builtin import ToolSearchTool
from ag2.tools.builtin.tool_search import ToolSearchToolSchema
from ag2.tools.types import FunctionToolSchema


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"{city}: sunny"


@tool
def get_stock_price(ticker: str) -> str:
    """Get the latest stock price for a ticker symbol."""
    return f"{ticker}: $100"


@pytest.mark.asyncio
class TestToolSearchSchemas:
    async def test_default_mode_is_regex(self, context: Context) -> None:
        [search, _] = await ToolSearchTool(get_weather).schemas(context)

        assert isinstance(search, ToolSearchToolSchema)
        assert search.type == "tool_search"
        assert search.mode == "regex"

    async def test_bm25_mode(self, context: Context) -> None:
        [search, _] = await ToolSearchTool(get_weather, mode="bm25").schemas(context)

        assert isinstance(search, ToolSearchToolSchema)
        assert search.mode == "bm25"

    async def test_wrapped_tools_are_marked_deferred(self, context: Context) -> None:
        [search, *wrapped] = await ToolSearchTool(get_weather, get_stock_price).schemas(context)

        assert isinstance(search, ToolSearchToolSchema)
        names: list[str] = []
        for schema in wrapped:
            assert isinstance(schema, FunctionToolSchema)
            assert schema.defer_loading is True
            names.append(schema.function.name)
        assert sorted(names) == ["get_stock_price", "get_weather"]


def test_tool_search_name() -> None:
    assert ToolSearchTool(get_weather).name == "tool_search"


def test_tool_search_requires_at_least_one_tool() -> None:
    with pytest.raises(ValueError, match="at least one tool"):
        ToolSearchTool()


def test_duplicate_wrapped_tool_names_raise() -> None:
    with pytest.raises(ToolConflictError, match="get_weather"):
        ToolSearchTool(get_weather, get_weather)


@pytest.mark.asyncio
async def test_deferred_tool_can_still_be_called_by_name() -> None:
    call = ToolCallEvent("get_weather", arguments='{"city": "Tokyo"}')
    config = TrackingConfig(TestConfig(call, "Done"))
    agent = Agent("weather", config=config, tools=[ToolSearchTool(get_weather, get_stock_price)])

    await agent.ask("Weather in Tokyo?")

    [initial, final] = config.calls
    deferred = [schema for schema in initial.tools if isinstance(schema, FunctionToolSchema) and schema.defer_loading]
    assert sorted(schema.function.name for schema in deferred) == ["get_stock_price", "get_weather"]
    assert ToolResultEvent.from_call(call, "Tokyo: sunny") in final.messages
