# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context, tool
from ag2.config.openai.mappers import tool_to_api, tool_to_responses_api
from test.config._helpers import search_docs


@tool
def ask_human() -> str:
    """Ask the human for input."""
    return "yes"


@pytest.mark.asyncio
async def test_function_parameters(context: Context) -> None:
    [schema] = await tool(search_docs).schemas(context)
    function = {
        "name": "search_docs",
        "description": "Search documentation by query.",
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "query": {"title": "Query", "type": "string"},
                "limit": {"title": "Limit", "type": "integer", "minimum": 1, "default": 5},
            },
            "required": ["query"],
        },
    }
    assert tool_to_api(schema) == {"type": "function", "function": function}
    assert tool_to_responses_api(schema) == {"type": "function", **function}


@pytest.mark.asyncio
async def test_parameterless_function_has_an_empty_object_schema(context: Context) -> None:
    [schema] = await ask_human.schemas(context)
    function = {
        "name": "ask_human",
        "description": "Ask the human for input.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    }
    assert tool_to_api(schema) == {"type": "function", "function": function}
    assert tool_to_responses_api(schema) == {"type": "function", **function}
