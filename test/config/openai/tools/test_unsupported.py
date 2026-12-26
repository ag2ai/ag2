# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context, tool
from ag2.config.openai.decisions_mappers import tool_to_api as tool_to_decisions_api
from ag2.config.openai.mappers import tool_to_api, tool_to_responses_api
from ag2.exceptions import UnsupportedToolError
from ag2.tools.builtin import (
    AnthropicBashTool,
    GoogleMapsTool,
    MemoryTool,
    RetrievalTool,
    SkillsTool,
    ToolSearchTool,
    WebFetchTool,
    XSearchTool,
)
from ag2.tools.types import Tool
from test.config._helpers import builtin_tools, tool_id


@tool
def lookup(order_id: str) -> str:
    return order_id


def unsupported_by_responses() -> list[Tool]:
    return [WebFetchTool(), MemoryTool(), XSearchTool(), RetrievalTool("kb_123"), GoogleMapsTool(), AnthropicBashTool()]


@pytest.mark.asyncio
class TestCompletionsApi:
    @pytest.mark.parametrize("rejected", builtin_tools(), ids=tool_id)
    async def test_builtin(self, rejected: Tool, context: Context) -> None:
        [schema, *_] = await rejected.schemas(context)
        with pytest.raises(UnsupportedToolError, match=f"`{schema.type}`.*`openai-completions`"):
            tool_to_api(schema)

    async def test_deferred_function(self, context: Context) -> None:
        _, deferred = await ToolSearchTool(lookup).schemas(context)
        with pytest.raises(UnsupportedToolError, match="defer_loading.*openai-completions"):
            tool_to_api(deferred)


@pytest.mark.asyncio
class TestResponsesApi:
    @pytest.mark.parametrize("rejected", unsupported_by_responses(), ids=tool_id)
    async def test_builtin(self, rejected: Tool, context: Context) -> None:
        [schema] = await rejected.schemas(context)
        with pytest.raises(UnsupportedToolError, match=f"`{schema.type}`.*`openai-responses`"):
            tool_to_responses_api(schema)

    async def test_skills_are_not_standalone_tools(self, context: Context) -> None:
        [schema] = await SkillsTool("pptx").schemas(context)
        with pytest.raises(UnsupportedToolError, match="skills.*openai-responses"):
            tool_to_responses_api(schema)


@pytest.mark.asyncio
@pytest.mark.parametrize("rejected", [lookup, *builtin_tools()], ids=tool_id)
async def test_decisions_rejects_all_tools(rejected: Tool, context: Context) -> None:
    for schema in await rejected.schemas(context):
        with pytest.raises(UnsupportedToolError, match=f"`{schema.type}`.*`openai-decisions`"):
            tool_to_decisions_api(schema)
