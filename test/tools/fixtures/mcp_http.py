# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Serve a third-party SDK tool catalog over loopback HTTP."""

from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager

from mcp.server.context import ServerRequestContext
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    ElicitResult,
    ListToolsResult,
    PaginatedRequestParams,
    TextContent,
)
from mcp.types import Tool as MCPTool
from starlette.applications import Starlette
from starlette.routing import Mount

from ag2 import Agent
from ag2.events import HumanInputRequest, ToolCallEvent, ToolResultEvent, ToolResultsEvent
from ag2.hitl import HumanHook
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import MCPElicitationRequest, MCPToolkit
from ag2.tools.types import FunctionToolSchema, ToolSchema
from test._serving import serving


@asynccontextmanager
async def serve_mcp(server: Server) -> AsyncGenerator[str]:
    manager = StreamableHTTPSessionManager(server, json_response=True)
    app = Starlette(routes=[Mount("/", app=manager.asgi_app)])
    async with manager.run(), serving(app) as url:
        yield f"{url}/"


def page(*tools: str | MCPTool, next_cursor: str | None = None) -> ListToolsResult:
    return ListToolsResult(
        tools=[MCPTool(name=tool, inputSchema={"type": "object"}) if isinstance(tool, str) else tool for tool in tools],
        nextCursor=next_cursor,
    )


class Catalog:
    def __init__(
        self,
        pages: dict[str | None, ListToolsResult | Exception],
        result: CallToolResult | None = None,
    ) -> None:
        self.pages = pages
        self.result = result
        self.cursors: list[str | None] = []
        self.calls: list[tuple[str, dict[str, object] | None]] = []
        self.server = Server("catalog", on_list_tools=self.list_tools, on_call_tool=self.call_tool)

    async def list_tools(self, ctx: ServerRequestContext, params: PaginatedRequestParams | None) -> ListToolsResult:
        cursor = params.cursor if params else None
        self.cursors.append(cursor)
        result = self.pages[cursor]
        if isinstance(result, Exception):
            raise result
        return result

    async def call_tool(self, ctx: ServerRequestContext, params: CallToolRequestParams) -> CallToolResult:
        self.calls.append((params.name, params.arguments))
        return self.result or CallToolResult(content=[TextContent(type="text", text=f"called {params.name}")])


class Answer:
    def __init__(self, answer: str | ElicitResult) -> None:
        self.answer = answer
        self.requests: list[MCPElicitationRequest] = []

    @property
    def questions(self) -> list[str]:
        return [request.content for request in self.requests]

    def __call__(self, request: HumanInputRequest) -> str | ElicitResult:
        assert isinstance(request, MCPElicitationRequest)
        self.requests.append(request)
        return self.answer


async def run_tool(
    toolkit: MCPToolkit,
    call: ToolCallEvent,
    *,
    human: HumanHook | None = None,
    tracking: TrackingConfig | None = None,
    variables: dict[str, object] | None = None,
) -> ToolResultEvent:
    """Return the single tool result sent back to the calling agent's model, including failures."""
    if tracking is None:
        tracking = TrackingConfig(TestConfig(call, "done", raise_tool_errors=False))
    agent = Agent("caller", tools=[toolkit], config=tracking)
    await agent.ask("Call the tool", hitl_hook=human, variables=variables)
    message = tracking.calls[-1].messages[-1]
    assert isinstance(message, ToolResultsEvent)
    [result] = message.results
    assert result.parent_id == call.id
    return result


def function_names(schemas: Iterable[ToolSchema]) -> list[str]:
    names = []
    for schema in schemas:
        assert isinstance(schema, FunctionToolSchema)
        names.append(schema.function.name)
    return names
