# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context
from ag2.config.gemini.decisions_mappers import tool_to_api
from ag2.config.gemini.mappers import build_tools
from ag2.exceptions import UnsupportedToolError
from ag2.tools.builtin import CodeExecutionTool, FileSearchTool, GoogleMapsTool, WebFetchTool, WebSearchTool
from ag2.tools.tool import Tool
from test.config._helpers import builtin_tools, tool_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool",
    builtin_tools(excluding=(WebSearchTool, WebFetchTool, GoogleMapsTool, CodeExecutionTool)),
    ids=tool_id,
)
async def test_unsupported_on_both_apis(context: Context, tool: Tool) -> None:
    [schema, *_] = await tool.schemas(context)
    with pytest.raises(UnsupportedToolError, match=f"`{schema.type}` for provider `gemini`"):
        build_tools([schema])
    with pytest.raises(UnsupportedToolError, match=f"`{schema.type}` for provider `gemini-decisions`"):
        tool_to_api(schema)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool",
    [WebSearchTool(), WebFetchTool(), FileSearchTool(store_names=["store"]), GoogleMapsTool(), CodeExecutionTool()],
    ids=tool_id,
)
async def test_decisions_also_rejects_generate_content_builtins(context: Context, tool: Tool) -> None:
    [schema] = await tool.schemas(context)
    with pytest.raises(UnsupportedToolError, match=f"`{schema.type}` for provider `gemini-decisions`"):
        tool_to_api(schema)
