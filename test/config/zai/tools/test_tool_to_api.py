# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context, tool
from ag2.config.zai.mappers import tool_to_api
from test.config._helpers import ask_human, search_docs


@pytest.mark.asyncio
class TestFunctionTool:
    async def test_parameters(self, context: Context) -> None:
        [schema] = await tool(search_docs).schemas(context)

        assert tool_to_api(schema) == {
            "type": "function",
            "function": {
                "name": "search_docs",
                "description": "Search documentation by query.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"title": "Query", "type": "string"},
                        "limit": {"title": "Limit", "type": "integer", "minimum": 1, "default": 5},
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        }

    @pytest.mark.parametrize("parameters", [None, {"type": "null"}], ids=["generated", "explicit-null"])
    async def test_parameterless_tool_is_an_object(self, context: Context, parameters: dict[str, str] | None) -> None:
        [schema] = await tool(ask_human, schema=parameters).schemas(context)

        assert tool_to_api(schema) == {
            "type": "function",
            "function": {
                "name": "ask_human",
                "description": "Ask the human for input.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        }
