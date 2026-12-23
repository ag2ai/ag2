# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from fast_depends.use import SerializerCls

from ag2 import Context, MemoryStream
from ag2.config import LiteLLMConfig
from ag2.events import ModelRequest, TextInput
from ag2.exceptions import UnsupportedToolError
from ag2.tools.builtin.anthropic_bash import AnthropicBashTool
from ag2.tools.builtin.code_execution import CodeExecutionTool
from ag2.tools.builtin.file_search import FileSearchTool
from ag2.tools.builtin.google_maps import GoogleMapsTool
from ag2.tools.builtin.image_generation import ImageGenerationTool
from ag2.tools.builtin.mcp_server import MCPServerTool
from ag2.tools.builtin.memory import MemoryTool
from ag2.tools.builtin.retrieval import RetrievalTool
from ag2.tools.builtin.shell import ShellTool
from ag2.tools.builtin.skills import SkillsTool
from ag2.tools.builtin.web_fetch import WebFetchTool
from ag2.tools.builtin.web_search import WebSearchTool
from ag2.tools.builtin.x_search import XSearchTool
from ag2.tools.schemas import ToolSchema
from ag2.tools.types import Tool

from ..conftest import FakeProvider


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool",
    [
        pytest.param(WebSearchTool(), id="web_search"),
        pytest.param(WebFetchTool(), id="web_fetch"),
        pytest.param(CodeExecutionTool(), id="code_execution"),
        pytest.param(ShellTool(), id="shell"),
        pytest.param(MemoryTool(), id="memory"),
        pytest.param(ImageGenerationTool(), id="image_generation"),
        pytest.param(
            MCPServerTool(server_url="https://mcp.example.com/sse", server_label="example-mcp"), id="mcp_server"
        ),
        pytest.param(SkillsTool("pptx"), id="skills"),
        pytest.param(XSearchTool(), id="x_search"),
        pytest.param(RetrievalTool("kb_123"), id="retrieval"),
        pytest.param(FileSearchTool(vector_store_ids=["vs_1"]), id="file_search"),
        pytest.param(GoogleMapsTool(), id="google_maps"),
        pytest.param(AnthropicBashTool(), id="anthropic_bash"),
    ],
)
async def test_builtin_tool_is_refused_before_any_request(
    tool: Tool, context: Context, fake_provider: FakeProvider
) -> None:
    [schema] = await tool.schemas(context)

    with pytest.raises(UnsupportedToolError):
        await _ask(fake_provider, schema)

    assert fake_provider.requests == []


@pytest.mark.asyncio
async def test_tool_search_is_refused_before_any_request(
    tool_search_schema: ToolSchema, fake_provider: FakeProvider
) -> None:
    with pytest.raises(UnsupportedToolError):
        await _ask(fake_provider, tool_search_schema)

    assert fake_provider.requests == []


async def _ask(provider: FakeProvider, schema: ToolSchema) -> None:
    client = LiteLLMConfig(model="openai/test-model", api_key="sk-test", base_url=f"{provider.base_url}/v1").create()
    await client(
        messages=[ModelRequest([TextInput("go")])],
        context=Context(stream=MemoryStream()),
        tools=[schema],
        response_schema=None,
        serializer=SerializerCls,
    )
