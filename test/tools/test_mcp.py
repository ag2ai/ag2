# Copyright (c) 2023 - 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import base64
from typing import Any

import pytest

pytest.importorskip("mcp")

from mcp.types import (
    AudioContent,
    BlobResourceContents,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    ListToolsResult,
    ResourceLink,
    TextContent,
    TextResourceContents,
)
from mcp.types import Tool as MCPTool

from ag2 import Agent, Context
from ag2.events import (
    BinaryInput,
    BinaryType,
    TextInput,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResultEvent,
    ToolResultsEvent,
    UrlInput,
)
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import MCPServerConfig, MCPToolkit, ToolResult
from ag2.tools.types import FunctionDefinition, FunctionToolSchema
from test.tools.fixtures.mcp_http import Catalog, function_names, page, run_tool, serve_mcp


@pytest.mark.asyncio
async def test_tool_registered_from_http_mcp_server(context: Context) -> None:
    remote = MCPTool(
        name="test_tool_name",
        description="test_tool_description",
        inputSchema={
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "The message to send"},
                "count": {"type": "integer", "description": "How many times"},
            },
            "required": ["message"],
        },
    )
    catalog = Catalog({None: ListToolsResult(tools=[remote])})
    async with serve_mcp(catalog.server) as url:
        [schema] = await MCPToolkit(url).schemas(context)

    assert isinstance(schema, FunctionToolSchema)
    assert schema.function == FunctionDefinition(
        name="test_tool_name", description="test_tool_description", parameters=remote.input_schema
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output_schema",
    [None, {"type": "object", "properties": {"count": {"type": "integer"}}}],
    ids=["undeclared", "declared"],
)
class TestMCPToolResult:
    async def test_agent_receives_text_content(self, output_schema: dict[str, Any] | None) -> None:
        echo = MCPTool(name="echo", inputSchema={"type": "object"}, outputSchema=output_schema)
        response = CallToolResult(
            content=[TextContent(type="text", text="hello world")],
            structuredContent={"count": 2} if output_schema is not None else None,
        )
        catalog = Catalog({None: page(echo)}, response)
        call = ToolCallEvent(name="echo")
        tracking = TrackingConfig(TestConfig(call, "done"))
        async with serve_mcp(catalog.server) as url:
            agent = Agent("test", tools=[MCPToolkit(url)], config=tracking)
            result = await agent.ask("test")

        assert result.body == "done"
        assert catalog.calls == [("echo", {})]
        initial, follow_up = tracking.calls
        [schema] = initial.tools
        assert isinstance(schema, FunctionToolSchema)
        assert schema.function == FunctionDefinition(
            name="echo", parameters={"type": "object"}, output_schema=output_schema
        )
        message = follow_up.messages[-1]
        assert message == ToolResultsEvent([ToolResultEvent.from_call(call, "hello world")])

    async def test_error_is_not_reported_as_success(self, output_schema: dict[str, Any] | None) -> None:
        search = MCPTool(name="search", inputSchema={"type": "object"}, outputSchema=output_schema)
        failure = CallToolResult(isError=True, content=[TextContent(type="text", text="lookup failed")])
        catalog = Catalog({None: page(search)}, failure)
        async with serve_mcp(catalog.server) as url:
            result = await run_tool(MCPToolkit(url), ToolCallEvent(name="search"))

        assert isinstance(result, ToolErrorEvent)
        assert "lookup failed" in str(result.error)
        assert catalog.calls == [("search", {})]


@pytest.mark.asyncio
async def test_tool_name_prefix_namespaces_local_name_but_calls_remote_name() -> None:
    catalog = Catalog({None: page("search")})
    call = ToolCallEvent(name="github_search", arguments='{"query": "ag2"}')
    tracking = TrackingConfig(TestConfig(call, "done"))
    async with serve_mcp(catalog.server) as url:
        toolkit = MCPToolkit(MCPServerConfig(server_url=url, tool_name_prefix="github_"))
        result = await Agent("test", tools=[toolkit], config=tracking).ask("search")

    assert result.body == "done"
    first, follow_up = tracking.calls
    assert function_names(first.tools) == ["github_search"]
    assert catalog.calls == [("search", {"query": "ag2"})]
    assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "called search")])


@pytest.mark.asyncio
async def test_prefixes_keep_two_servers_exposing_the_same_tool_name_apart() -> None:
    github = Catalog({None: page("search")})
    docs = Catalog({None: page("search")})
    tracking = TrackingConfig(TestConfig(ToolCallEvent(name="docs_search"), "done"))
    async with serve_mcp(github.server) as github_url, serve_mcp(docs.server) as docs_url:
        agent = Agent(
            "test",
            tools=[
                MCPToolkit(MCPServerConfig(server_url=github_url, tool_name_prefix="github_")),
                MCPToolkit(MCPServerConfig(server_url=docs_url, tool_name_prefix="docs_")),
            ],
            config=tracking,
        )
        result = await agent.ask("search")

    assert result.body == "done"
    assert function_names(tracking.calls[0].tools) == ["github_search", "docs_search"]
    assert github.calls == []
    assert docs.calls == [("search", {})]


@pytest.mark.asyncio
async def test_mcp_content_blocks_reach_the_model_as_typed_inputs() -> None:
    image_bytes = b"\x89PNG\r\n\x1a\nfake-image-bytes"
    audio_bytes = b"fake-audio-bytes"
    blob_bytes = b"fake-blob-bytes"
    content = CallToolResult(
        content=[
            TextContent(type="text", text="hello"),
            ImageContent(type="image", data=base64.b64encode(image_bytes).decode("ascii"), mimeType="image/png"),
            AudioContent(type="audio", data=base64.b64encode(audio_bytes).decode("ascii"), mimeType="audio/wav"),
            ResourceLink(
                type="resource_link", name="doc", uri="https://example.com/doc.pdf", mimeType="application/pdf"
            ),
            EmbeddedResource(
                type="resource",
                resource=TextResourceContents(
                    uri="file:///etc/hosts", text="127.0.0.1 localhost", mimeType="text/plain"
                ),
            ),
            EmbeddedResource(
                type="resource",
                resource=BlobResourceContents(
                    uri="file:///tmp/blob.bin", blob=base64.b64encode(blob_bytes).decode("ascii"), mimeType="image/jpeg"
                ),
            ),
        ]
    )
    catalog = Catalog({None: page("multi")}, content)
    call = ToolCallEvent(name="multi")
    tracking = TrackingConfig(TestConfig(call, "done"))
    async with serve_mcp(catalog.server) as url:
        await Agent("test", tools=[MCPToolkit(url)], config=tracking).ask("show me")

    expected = ToolResult(
        TextInput(content="hello"),
        BinaryInput(data=image_bytes, media_type="image/png", kind=BinaryType.IMAGE),
        BinaryInput(data=audio_bytes, media_type="audio/wav", kind=BinaryType.AUDIO),
        UrlInput("https://example.com/doc.pdf", kind=BinaryType.DOCUMENT),
        TextInput(content="127.0.0.1 localhost"),
        BinaryInput(data=blob_bytes, media_type="image/jpeg", kind=BinaryType.IMAGE),
    )
    _, follow_up = tracking.calls
    assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, expected)])
