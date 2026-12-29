# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context, tool
from ag2.config.bedrock.mappers import tool_to_api
from test.config._helpers import ask_human, echo, search_docs


@pytest.mark.asyncio
async def test_function_parameters(context: Context) -> None:
    [schema] = await tool(search_docs).schemas(context)

    assert tool_to_api(schema) == {
        "toolSpec": {
            "name": "search_docs",
            "description": "Search documentation by query.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "query": {"title": "Query", "type": "string"},
                        "limit": {"title": "Limit", "type": "integer", "minimum": 1, "default": 5},
                    },
                    "required": ["query"],
                },
            },
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("parameters", [None, {"type": "null"}], ids=["generated", "explicit-null"])
async def test_parameterless_tool(context: Context, parameters: dict[str, str] | None) -> None:
    [schema] = await tool(ask_human, schema=parameters).schemas(context)

    assert tool_to_api(schema) == {
        "toolSpec": {
            "name": "ask_human",
            "description": "Ask the human for input.",
            "inputSchema": {"json": {"type": "object", "properties": {}}},
        },
    }


@pytest.mark.asyncio
async def test_empty_description_is_omitted(context: Context) -> None:
    [schema] = await tool(echo).schemas(context)

    assert tool_to_api(schema) == {
        "toolSpec": {"name": "echo", "inputSchema": {"json": {"type": "object", "properties": {}}}},
    }
