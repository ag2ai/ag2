# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Discover a paginated third-party catalog through the real HTTP MCP transport."""

import asyncio

import pytest

pytest.importorskip("mcp")

from mcp.server.context import ServerRequestContext
from mcp.shared.exceptions import MCPError
from mcp.types import ListToolsResult, PaginatedRequestParams
from mcp.types import Tool as MCPTool

from ag2 import Agent, Context
from ag2.events import ToolCallEvent, ToolResultEvent, ToolResultsEvent
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import MCPServerConfig, MCPToolkit
from ag2.tools.toolkits.mcp_server.types import ProtocolMode
from ag2.tools.types import FunctionDefinition, FunctionToolSchema
from test.tools.fixtures.mcp_http import Catalog, function_names, page, serve_mcp


class EndlessCatalog(Catalog):
    """A server with one more page every time, each behind a cursor never served before."""

    async def list_tools(self, ctx: ServerRequestContext, params: PaginatedRequestParams | None) -> ListToolsResult:
        self.cursors.append(params.cursor if params else None)
        return page(f"tool{len(self.cursors)}", next_cursor=f"page{len(self.cursors)}")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["legacy", "auto"])
@pytest.mark.parametrize("empty_first_page", [False, True])
async def test_discovers_all_pages_and_caches_the_complete_catalog(
    context: Context, mode: ProtocolMode, empty_first_page: bool
) -> None:
    names = [] if empty_first_page else ["first"]
    catalog = Catalog({
        None: page(*names, next_cursor="opaque:/page+two="),
        "opaque:/page+two=": page(next_cursor=""),
        "": page("last"),
    })
    async with serve_mcp(catalog.server) as url:
        toolkit = MCPToolkit(MCPServerConfig(server_url=url, protocol_mode=mode))
        first, concurrent = await asyncio.gather(toolkit.schemas(context), toolkit.schemas(context))
        cached = await toolkit.schemas(context)

    assert [function_names(schemas) for schemas in (first, concurrent, cached)] == [names + ["last"]] * 3
    assert catalog.cursors == [None, "opaque:/page+two=", ""]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["legacy", "auto"])
class TestMCPOutputSchema:
    async def test_filtered_pages_preserve_output_schemas(self, context: Context, mode: ProtocolMode) -> None:
        # Only the modern protocol accepts an empty output schema.
        search_schema = {} if mode == "auto" else {"type": "object"}
        lookup = MCPTool(
            name="lookup", inputSchema={"type": "object"}, outputSchema={"title": "Record", "type": "object"}
        )
        search = MCPTool(name="search", inputSchema={"type": "object"}, outputSchema=search_schema)
        catalog = Catalog({
            None: page(lookup, "hidden", next_cursor="next"),
            "next": page("blocked", search),
        })
        async with serve_mcp(catalog.server) as url:
            toolkit = MCPToolkit(
                MCPServerConfig(
                    server_url=url,
                    protocol_mode=mode,
                    allowed_tools=["lookup", "search", "blocked"],
                    blocked_tools=["blocked"],
                    tool_name_prefix="remote_",
                )
            )
            first, second = await toolkit.schemas(context)

        assert catalog.calls == []
        assert catalog.cursors == [None, "next"]
        assert isinstance(first, FunctionToolSchema)
        assert isinstance(second, FunctionToolSchema)
        assert first.function == FunctionDefinition(
            name="remote_lookup", parameters={"type": "object"}, output_schema={"title": "Record", "type": "object"}
        )
        assert second.function == FunctionDefinition(
            name="remote_search", parameters={"type": "object"}, output_schema=search_schema
        )

    async def test_rediscovery_drops_a_removed_declaration(self, context: Context, mode: ProtocolMode) -> None:
        lookup = MCPTool(name="lookup", inputSchema={"type": "object"}, outputSchema={"type": "object"})
        catalog = Catalog({None: page(lookup, "search")})
        allowed = ["lookup"]
        async with serve_mcp(catalog.server) as url:
            toolkit = MCPToolkit(MCPServerConfig(server_url=url, protocol_mode=mode, allowed_tools=allowed))
            [original] = await toolkit.schemas(context)

            catalog.pages = {None: page("lookup", "search")}
            allowed.append("search")
            refreshed, _ = await toolkit.schemas(context)

        assert catalog.calls == []
        assert catalog.cursors == [None, None]
        assert isinstance(original, FunctionToolSchema)
        assert isinstance(refreshed, FunctionToolSchema)
        assert original.function == FunctionDefinition(
            name="lookup", parameters={"type": "object"}, output_schema={"type": "object"}
        )
        assert refreshed.function == FunctionDefinition(name="lookup", parameters={"type": "object"})


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["legacy", "auto"])
async def test_filters_and_calls_a_tool_from_a_later_page(context: Context, mode: ProtocolMode) -> None:
    catalog = Catalog({
        None: page("unlisted", next_cursor="next"),
        "next": page("blocked", "allowed"),
    })
    async with serve_mcp(catalog.server) as url:
        toolkit = MCPToolkit(
            MCPServerConfig(
                server_url=url,
                protocol_mode=mode,
                allowed_tools=["blocked", "allowed"],
                blocked_tools=["blocked"],
                tool_name_prefix="remote_",
            )
        )
        schemas = await toolkit.schemas(context)
        call = ToolCallEvent(name="remote_allowed")
        tracking = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("caller", tools=[toolkit], config=tracking)
        reply = await agent.ask("Call the allowed tool")

    assert reply.body == "done"
    assert function_names(schemas) == ["remote_allowed"]
    assert catalog.calls == [("allowed", {})]
    _, follow_up = tracking.calls
    assert follow_up.messages[-1] == ToolResultsEvent([ToolResultEvent.from_call(call, "called allowed")])


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["legacy", "auto"])
async def test_failed_later_page_leaves_discovery_retryable(context: Context, mode: ProtocolMode) -> None:
    catalog = Catalog({
        None: page("stale", next_cursor="next"),
        "next": MCPError(code=-32603, message="next page unavailable"),
    })
    async with serve_mcp(catalog.server) as url:
        toolkit = MCPToolkit(MCPServerConfig(server_url=url, protocol_mode=mode))
        with pytest.RaisesGroup(pytest.RaisesExc(MCPError, match="next page unavailable"), flatten_subgroups=True):
            await toolkit.schemas(context)
        assert toolkit.tools == ()

        catalog.pages = {None: page("fresh", next_cursor="next"), "next": page("last")}
        schemas = await toolkit.schemas(context)

    assert function_names(schemas) == ["fresh", "last"]
    assert catalog.cursors == [None, "next", None, "next"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["legacy", "auto"])
@pytest.mark.parametrize("cycle", [False, True])
async def test_repeated_cursor_does_not_loop(context: Context, mode: ProtocolMode, cycle: bool) -> None:
    catalog = Catalog({
        None: page("first", next_cursor="a"),
        "a": page("second", next_cursor="b" if cycle else "a"),
        "b": page("third", next_cursor="a"),
    })
    async with serve_mcp(catalog.server) as url:
        toolkit = MCPToolkit(MCPServerConfig(server_url=url, protocol_mode=mode))
        async with asyncio.timeout(10):
            with pytest.raises(RuntimeError, match="repeated pagination cursor"):
                await toolkit.schemas(context)
        assert toolkit.tools == ()

    assert catalog.cursors == ([None, "a", "b"] if cycle else [None, "a"])


@pytest.mark.asyncio
@pytest.mark.timeout(90)
async def test_endless_fresh_cursors_stop_at_the_page_cap(context: Context) -> None:
    catalog = EndlessCatalog({})
    async with serve_mcp(catalog.server) as url:
        toolkit = MCPToolkit(MCPServerConfig(server_url=url))
        async with asyncio.timeout(60):
            with pytest.raises(RuntimeError, match="did not end tools/list pagination") as failure:
                await toolkit.schemas(context)
        assert toolkit.tools == ()

    # No cursor ever repeats, so only the cap ends the walk.
    assert len(set(catalog.cursors)) == len(catalog.cursors) > 1
    assert f"within {len(catalog.cursors)} pages" in str(failure.value)
