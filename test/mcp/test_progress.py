# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from mcp.types import LoggingMessageNotificationParams, TextContent

from ag2 import Agent
from ag2.events import ModelMessageChunk, ToolCallEvent
from ag2.mcp import MCPServer
from ag2.mcp.testing import connect
from ag2.testing import TestConfig


def _streamer(*chunks: str) -> Agent:
    return Agent("streamer", config=TestConfig(*(ModelMessageChunk(chunk) for chunk in chunks), "".join(chunks)))


@pytest.mark.asyncio
class TestProgress:
    async def test_chunks_forwarded_as_progress(self) -> None:
        server = MCPServer(_streamer("Hello, ", "world!"))

        updates: list[tuple[float, float | None, str | None]] = []

        async def on_progress(progress: float, total: float | None, message: str | None) -> None:
            updates.append((progress, total, message))

        async with connect(server) as session:
            result = await session.call_tool("ask", {"message": "hi"}, progress_callback=on_progress)

        assert result.is_error is False
        # One progress notification per streamed chunk, monotonically increasing.
        assert [m for _, _, m in updates] == ["Hello, ", "world!"]
        assert [p for p, _, _ in updates] == [1.0, 2.0]
        # Final body is still returned in full.
        reply, _trailer = result.content
        assert reply == TextContent(type="text", text="Hello, world!")

    async def test_no_progress_without_token(self) -> None:
        server = MCPServer(_streamer("a", "b"))

        # No progress_callback => no progressToken => the call still succeeds.
        async with connect(server) as session:
            result = await session.call_tool("ask", {"message": "hi"})

        assert result.is_error is False

    async def test_progress_disabled(self) -> None:
        server = MCPServer(_streamer("a", "b"), stream_progress=False)

        updates: list[str | None] = []

        async def on_progress(progress: float, total: float | None, message: str | None) -> None:
            updates.append(message)

        async with connect(server) as session:
            result = await session.call_tool("ask", {"message": "hi"}, progress_callback=on_progress)

        assert result.is_error is False
        assert updates == []

    async def test_tool_events_are_logged(self) -> None:
        # An agent that makes a tool call emits ToolCall/ToolResult events, which
        # the progress forwarder reports as MCP log notifications.
        agent = Agent("tooler", config=TestConfig(ToolCallEvent(name="ping", arguments="{}"), "done"))

        @agent.tool
        def ping() -> str:
            return "pong"

        logs: list[object] = []

        async def record(params: LoggingMessageNotificationParams) -> None:
            logs.append(params.data)

        async with connect(MCPServer(agent), logging_callback=record) as session:
            result = await session.call_tool("ask", {"message": "go"})

        assert logs == ["tool call: ping", "tool result: ping"]
        assert result.is_error is False
        reply, _trailer = result.content
        assert reply == TextContent(type="text", text="done")
