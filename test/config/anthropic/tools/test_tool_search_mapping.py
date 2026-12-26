# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Literal

import pytest

from ag2 import Context
from ag2.config.anthropic.mappers import tool_to_api
from ag2.tools import tool
from ag2.tools.builtin.tool_search import ToolSearchTool


def get_weather() -> str:
    """Current weather."""
    return "Sunny"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["regex", "bm25"])
async def test_search_defers_only_its_members(context: Context, mode: Literal["regex", "bm25"]) -> None:
    weather = tool(get_weather)
    search, deferred = await ToolSearchTool(weather, mode=mode).schemas(context)
    [eager] = await weather.schemas(context)

    expected = {
        "name": "get_weather",
        "description": "Current weather.",
        "input_schema": {"type": "object", "properties": {}},
    }
    assert tool_to_api(search) == {"type": f"tool_search_tool_{mode}_20251119", "name": f"tool_search_tool_{mode}"}
    assert tool_to_api(deferred) == {**expected, "defer_loading": True}
    assert tool_to_api(eager) == expected
