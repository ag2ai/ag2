# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from xai_sdk.proto import chat_pb2

from ag2 import Context
from ag2.config.xai.mappers import tool_to_api
from ag2.exceptions import BlockedToolsUnsupportedError
from ag2.tools.builtin import MCPServerTool


@pytest.mark.asyncio
class TestMCPServer:
    @pytest.mark.parametrize(
        ("token", "headers", "authorization", "extra_headers"),
        [
            pytest.param(None, None, None, {}, id="required-fields"),
            pytest.param("token", None, "Bearer token", {}, id="bearer-token"),
            pytest.param(
                "fallback",
                {"aUtHoRiZaTiOn": "Bearer explicit", "X-Tenant": "acme"},
                "Bearer explicit",
                {"X-Tenant": "acme"},
                id="explicit-authorization-wins",
            ),
        ],
    )
    async def test_authorization_and_extra_headers(
        self,
        context: Context,
        token: str | None,
        headers: dict[str, str] | None,
        authorization: str | None,
        extra_headers: dict[str, str],
    ) -> None:
        tool = MCPServerTool(
            server_url="https://mcp.example.com/sse", server_label="ex", authorization_token=token, headers=headers
        )
        [schema] = await tool.schemas(context)

        assert tool_to_api(schema) == chat_pb2.Tool(
            mcp=chat_pb2.MCP(
                server_url="https://mcp.example.com/sse",
                server_label="ex",
                authorization=authorization,
                extra_headers=extra_headers,
            )
        )

    async def test_description_and_allowed_tools(self, context: Context) -> None:
        tool = MCPServerTool(
            server_url="https://mcp.example.com/sse",
            server_label="ex",
            description="Docs",
            allowed_tools=["search", "fetch"],
        )
        [schema] = await tool.schemas(context)

        assert tool_to_api(schema) == chat_pb2.Tool(
            mcp=chat_pb2.MCP(
                server_url="https://mcp.example.com/sse",
                server_label="ex",
                server_description="Docs",
                allowed_tool_names=["search", "fetch"],
            )
        )

    @pytest.mark.parametrize("allowed_tools", [None, ["search", "fetch", "delete"]])
    async def test_blocked_tools_are_never_silently_dropped(
        self, context: Context, allowed_tools: list[str] | None
    ) -> None:
        tool = MCPServerTool(
            server_url="https://mcp.example.com/sse",
            server_label="ex",
            allowed_tools=allowed_tools,
            blocked_tools=["delete"],
        )
        [schema] = await tool.schemas(context)

        with pytest.raises(BlockedToolsUnsupportedError, match="blocked_tools"):
            tool_to_api(schema)
