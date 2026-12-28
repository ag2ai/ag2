# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context, tool
from ag2.tools.builtin import ToolSearchTool
from ag2.tools.types import FunctionToolSchema


def get_weather(location: str) -> str:
    """Get the weather at a location."""
    return location


def test_plain_tool_has_defer_loading_false() -> None:
    assert tool(get_weather).schema.defer_loading is False


@pytest.mark.asyncio
async def test_wrapping_in_tool_search_defers_the_tool(context: Context) -> None:
    [_, deferred] = await ToolSearchTool(tool(get_weather)).schemas(context)

    assert isinstance(deferred, FunctionToolSchema)
    assert deferred.function.name == "get_weather"
    assert deferred.defer_loading is True


@pytest.mark.asyncio
async def test_wrapping_does_not_mutate_the_original_schema(context: Context) -> None:
    weather = tool(get_weather)
    await ToolSearchTool(weather).schemas(context)

    [original] = await weather.schemas(context)
    assert original.defer_loading is False
