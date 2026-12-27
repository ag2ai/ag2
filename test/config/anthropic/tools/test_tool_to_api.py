# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context
from ag2.config.anthropic.mappers import tool_to_api
from ag2.tools import tool
from test.config._helpers import ask_human, search_docs


@pytest.mark.asyncio
async def test_function_parameters(context: Context) -> None:
    [schema] = await tool(search_docs).schemas(context)

    assert tool_to_api(schema) == {
        "name": "search_docs",
        "description": "Search documentation by query.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"title": "Query", "type": "string"},
                "limit": {"title": "Limit", "type": "integer", "minimum": 1, "default": 5},
            },
            "required": ["query"],
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("parameters", [None, {"type": "null"}], ids=["generated", "explicit-null"])
async def test_parameterless_function(context: Context, parameters: dict[str, str] | None) -> None:
    [schema] = await tool(ask_human, schema=parameters).schemas(context)

    assert tool_to_api(schema) == {
        "name": "ask_human",
        "description": "Ask the human for input.",
        "input_schema": {"type": "object", "properties": {}},
    }
