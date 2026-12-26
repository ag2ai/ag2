# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent, Context, tool
from ag2.config.dashscope.mappers import tool_to_api
from test.config._helpers import search_docs
from test.config.dashscope._helpers import payload, serve


@pytest.fixture
def search_definition() -> dict[str, object]:
    return {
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
            },
        },
    }


@pytest.mark.asyncio
class TestFunctionTool:
    async def test_function_parameters(self, context: Context, search_definition: dict[str, object]) -> None:
        [schema] = await tool(search_docs).schemas(context)

        assert tool_to_api(schema) == search_definition

    @pytest.mark.parametrize(
        "arguments", ['{"query": "tools", "limit": 2}', {"query": "tools", "limit": 2}], ids=["json", "object"]
    )
    async def test_tool_result_round_trip(
        self, arguments: str | dict[str, str | int], search_definition: dict[str, object]
    ) -> None:
        call = {"id": "call_1", "type": "function", "function": {"name": "search_docs", "arguments": arguments}}
        async with serve(payload([], tool_calls=[call], finish_reason="tool_calls"), payload("Two results.")) as server:
            agent = Agent("research", config=server.config(), tools=[search_docs])
            reply = await agent.ask("Find tools")

        assert await reply.content() == "Two results."
        user = {"role": "user", "content": "Find tools"}
        assistant = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search_docs", "arguments": '{"query": "tools", "limit": 2}'},
                }
            ],
        }
        result = {"role": "tool", "tool_call_id": "call_1", "content": "Found 2 results for tools"}
        parameters = {"result_format": "message", "tools": [search_definition]}
        assert server.requests == [
            {"model": "qwen-vl-max", "parameters": parameters, "input": {"messages": [user]}},
            {"model": "qwen-vl-max", "parameters": parameters, "input": {"messages": [user, assistant, result]}},
        ]
