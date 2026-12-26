# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from google.genai import types

from ag2 import Context
from ag2.config.gemini.mappers import build_tool_config
from ag2.events import ModelMessage, ModelResponse
from ag2.tools import CodeExecutionTool, FileSearchTool, GoogleMapsTool, WebFetchTool, WebSearchTool
from ag2.tools.schemas import ToolSchema
from ag2.tools.tool import Tool
from test.config._helpers import tool_id

from .._helpers import GeminiAPI, candidate, generate, get_weather


def _server_side_tools() -> list[Tool]:
    return [
        WebSearchTool(),
        WebFetchTool(),
        CodeExecutionTool(),
        FileSearchTool(store_names=["projects/p/locations/l/fileSearchStores/s"]),
        GoogleMapsTool(),
    ]


@pytest.mark.asyncio
class TestServerSideInvocations:
    @pytest.mark.parametrize("tool", _server_side_tools(), ids=tool_id)
    async def test_only_mixed_tools_on_developer_api_need_flag(self, tool: Tool, context: Context) -> None:
        [server_side] = await tool.schemas(context)
        [function] = await get_weather.schemas(context)
        assert build_tool_config([server_side]) is None
        assert build_tool_config([function, server_side]) == types.ToolConfig(include_server_side_tool_invocations=True)
        assert build_tool_config([function, server_side], vertexai=True) is None

    @pytest.mark.parametrize("vertex", [False, True])
    @pytest.mark.parametrize("with_function", [False, True])
    async def test_mixed_tool_config_on_the_wire(
        self, api: GeminiAPI, context: Context, vertex: bool, with_function: bool
    ) -> None:
        config = api.vertex if vertex else api.config
        schemas: list[ToolSchema] = list(await WebSearchTool().schemas(context))
        tools: list[dict[str, object]] = [{"googleSearch": {}}]
        if with_function:
            schemas.extend(await get_weather.schemas(context))
            tools.append({
                "functionDeclarations": [
                    {
                        "name": "get_weather",
                        "description": "Get the current weather for a city.",
                        "parameters_json_schema": {
                            "type": "object",
                            "properties": {"city": {"title": "City", "type": "string"}},
                            "required": ["city"],
                        },
                    }
                ]
            })
        api.reply(candidate(types.Part(text="ok")))

        assert await generate(config, context, tools=schemas) == ModelResponse(ModelMessage("ok"))
        [request] = api.requests
        assert json.loads(request.content) == {
            "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
            "tools": tools,
            "generationConfig": {},
            **({"toolConfig": {"includeServerSideToolInvocations": True}} if with_function and not vertex else {}),
        }

    async def test_function_tools_alone_need_no_config(self, context: Context) -> None:
        [function] = await get_weather.schemas(context)
        assert build_tool_config([function]) is None

    async def test_all_builtins_mixed_with_function_tool(self, context: Context) -> None:
        schemas: list[ToolSchema] = list(await get_weather.schemas(context))
        for tool in _server_side_tools():
            schemas.extend(await tool.schemas(context))
        assert build_tool_config(schemas) == types.ToolConfig(include_server_side_tool_invocations=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("other", "vertex", "flag"), [(WebSearchTool(), False, None), (get_weather, False, True), (get_weather, True, None)]
)
async def test_combining_tools_preserves_geo_bias(
    context: Context, other: Tool, vertex: bool, flag: bool | None
) -> None:
    [maps] = await GoogleMapsTool(latitude=37.42, longitude=-122.08, language_code="en").schemas(context)
    [schema] = await other.schemas(context)
    assert build_tool_config([maps, schema], vertexai=vertex) == types.ToolConfig(
        retrieval_config=types.RetrievalConfig(
            lat_lng=types.LatLng(latitude=37.42, longitude=-122.08), language_code="en"
        ),
        include_server_side_tool_invocations=flag,
    )
