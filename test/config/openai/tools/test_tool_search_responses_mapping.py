# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Literal

import pytest

from ag2 import Context
from ag2.config.openai.mappers import tool_to_responses_api
from ag2.tools.builtin.tool_search import ToolSearchTool


def get_weather(city: str) -> str:
    """Get weather."""
    return city


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["regex", "bm25"])
async def test_search_defers_functions_without_sending_the_search_mode(
    context: Context, mode: Literal["regex", "bm25"]
) -> None:
    schemas = await ToolSearchTool(get_weather, mode=mode).schemas(context)
    assert [tool_to_responses_api(schema) for schema in schemas] == [
        {"type": "tool_search"},
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather.",
            "defer_loading": True,
            "parameters": {
                "type": "object",
                "properties": {"city": {"title": "City", "type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    ]
