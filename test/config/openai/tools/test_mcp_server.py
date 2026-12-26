# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context
from ag2.config.openai.mappers import tool_to_responses_api
from ag2.exceptions import BlockedToolsUnsupportedError
from ag2.tools.builtin.mcp_server import MCPServerTool


@pytest.mark.asyncio
class TestResponsesApi:
    @pytest.mark.parametrize(
        ("allowed", "description", "expected"),
        [
            (None, None, {}),
            (["search", "create"], None, {"allowed_tools": ["search", "create"]}),
            (None, "An example server", {"server_description": "An example server"}),
        ],
    )
    async def test_options(
        self, context: Context, allowed: list[str] | None, description: str | None, expected: dict[str, object]
    ) -> None:
        tool = MCPServerTool(
            server_url="https://mcp.example.com/sse",
            server_label="example-mcp",
            allowed_tools=allowed,
            description=description,
        )
        [schema] = await tool.schemas(context)
        assert tool_to_responses_api(schema) == {
            "type": "mcp",
            "server_label": "example-mcp",
            "server_url": "https://mcp.example.com/sse",
            "require_approval": "never",
            **expected,
        }

    @pytest.mark.parametrize("allowed", [None, ["search", "create", "delete"]])
    async def test_blocked_tools_are_never_silently_dropped(self, context: Context, allowed: list[str] | None) -> None:
        tool = MCPServerTool(
            server_url="https://mcp.example.com/sse",
            server_label="example-mcp",
            allowed_tools=allowed,
            blocked_tools=["delete"],
        )
        [schema] = await tool.schemas(context)
        with pytest.raises(BlockedToolsUnsupportedError, match="blocked_tools.*example-mcp"):
            tool_to_responses_api(schema)

    @pytest.mark.parametrize(
        ("headers", "token", "expected"),
        [
            (
                {"Authorization": "Bearer token123", "X-Custom": "value"},
                None,
                {"Authorization": "Bearer token123", "X-Custom": "value"},
            ),
            (None, "token123", {"Authorization": "Bearer token123"}),
            ({"Authorization": "Custom auth"}, "token123", {"Authorization": "Custom auth"}),
            ({"X-Custom": "value"}, "token123", {"Authorization": "Bearer token123", "X-Custom": "value"}),
        ],
    )
    async def test_explicit_headers_take_precedence(
        self, context: Context, headers: dict[str, str] | None, token: str | None, expected: dict[str, str]
    ) -> None:
        tool = MCPServerTool(
            server_url="https://mcp.example.com/sse",
            server_label="example-mcp",
            headers=headers,
            authorization_token=token,
        )
        [schema] = await tool.schemas(context)
        assert tool_to_responses_api(schema) == {
            "type": "mcp",
            "server_label": "example-mcp",
            "server_url": "https://mcp.example.com/sse",
            "require_approval": "never",
            "headers": expected,
        }
