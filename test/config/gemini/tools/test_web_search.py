# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from google.genai import types

from ag2 import Context
from ag2.config.gemini.mappers import build_tools
from ag2.tools.builtin.web_search import WebSearchTool

from .._helpers import get_weather


@pytest.mark.asyncio
async def test_defaults(context: Context) -> None:
    tool = WebSearchTool()

    [schema] = await tool.schemas(context)

    assert build_tools([schema]) == [
        types.Tool(google_search=types.GoogleSearch()),
    ]


@pytest.mark.asyncio
async def test_with_blocked_domains(context: Context) -> None:
    tool = WebSearchTool(blocked_domains=["spam.com", "ads.com"])

    [schema] = await tool.schemas(context)

    assert build_tools([schema]) == [
        types.Tool(google_search=types.GoogleSearch(exclude_domains=["spam.com", "ads.com"])),
    ]


@pytest.mark.asyncio
async def test_mixed_with_function_tool(context: Context) -> None:
    web_tool = WebSearchTool()
    [func_schema] = await get_weather.schemas(context)

    [web_schema] = await web_tool.schemas(context)

    assert build_tools([func_schema, web_schema]) == [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="get_weather",
                    description="Get the current weather for a city.",
                    parameters_json_schema={
                        "type": "object",
                        "properties": {"city": {"title": "City", "type": "string"}},
                        "required": ["city"],
                    },
                )
            ]
        ),
        types.Tool(google_search=types.GoogleSearch()),
    ]
