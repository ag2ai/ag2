# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Annotated

import pytest
from dirty_equals import IsPartialDict
from mcp.types import CallToolResult
from pydantic import BaseModel

from ag2 import Agent, Inject, Variable
from ag2.events import ModelResponse
from ag2.mcp import AskContext, MCPServer, Resource, mcp_tool
from ag2.mcp.executor import AgentExecutor
from ag2.mcp.testing import connect
from ag2.mcp.tools import MCPRequestContext
from ag2.testing import TestConfig, TrackingConfig

from ._helpers import greeter, request_context, text_of


class _Weather(BaseModel):
    city: str


@pytest.mark.asyncio
class TestContextProvider:
    @pytest.mark.parametrize(
        ("prompt", "expected"),
        [("custom system prompt", ("custom system prompt",)), (["first", "second"], ("first", "second"))],
    )
    async def test_provider_invoked_and_forwarded(self, prompt: str | list[str], expected: tuple[str, ...]) -> None:
        seen: dict[str, object] = {}

        async def provider(access: object) -> AskContext:
            seen["called"] = True
            seen["access"] = access
            return AskContext(variables={"x": 1}, prompt=prompt)

        config = TrackingConfig(TestConfig("hi"))
        server = MCPServer(Agent("greeter", config=config), context_provider=provider)
        async with connect(server) as session:
            result = await session.call_tool("ask", {"message": "hello"})

        assert seen == {"called": True, "access": None}
        [call] = config.calls
        assert call.prompt == expected
        assert call.variables == IsPartialDict({"x": 1})
        assert text_of(result) == "hi"

    async def test_ask_works_without_a_context_provider(self) -> None:
        async with connect(MCPServer(greeter(), sessions=False)) as session:
            result = await session.call_tool("ask", {"message": "hello"})

        assert text_of(result) == "hi"

    async def test_empty_message_is_error(self) -> None:
        async with connect(MCPServer(greeter())) as session:
            result = await session.call_tool("ask", {"message": ""})

        assert result.is_error is True

    async def test_provider_tools_field_forwarded(self) -> None:
        # AskContext.tools set (variables/prompt left None) exercises the tools
        # branch and the skipped variables/prompt branches.
        async def provider(access: object) -> AskContext:
            return AskContext(tools=[])

        async with connect(MCPServer(greeter(), context_provider=provider)) as session:
            result = await session.call_tool("ask", {"message": "hello"})

        assert text_of(result) == "hi"

    async def test_structured_output_none_is_error(self) -> None:
        # Object response_schema + an empty model reply -> content() is None ->
        # to_structured_dict is None -> the executor returns an isError result.
        agent = Agent("weather", config=TestConfig(ModelResponse(message=None)), response_schema=_Weather)
        executor = AgentExecutor(agent, stream_progress=False)
        result = await executor.call("ask", message="weather?", request_context=request_context())

        assert isinstance(result, CallToolResult)
        assert result.is_error is True


@pytest.mark.asyncio
class TestRequestScopedContext:
    async def test_resource_reads_resolve_variables_dependencies_and_mcp_context(self) -> None:
        async def provider(access: object) -> AskContext:
            return AskContext(variables={"tenant": "north"}, dependencies={"catalog": {"sku": "mug"}})

        async def read(
            tenant: Annotated[str, Variable("tenant")],
            catalog: Annotated[dict[str, str], Inject("catalog")],
            ctx: MCPRequestContext,
        ) -> str:
            return f"{tenant}:{catalog['sku']}:{ctx.session is not None}"

        server = MCPServer(
            Agent("g", config=TestConfig("hi")),
            resources=[Resource("catalog://card", "card", read)],
            context_provider=provider,
        )

        async with connect(server) as session:
            result = await session.read_resource("catalog://card")

        assert [c.model_dump() for c in result.contents] == [IsPartialDict({"text": "north:mug:True"})]

    async def test_resource_reads_do_not_receive_an_ag2_context(self) -> None:
        async def read(ctx: MCPRequestContext) -> str:
            return f"mcp={ctx.session is not None}"

        server = MCPServer(
            Agent("g", config=TestConfig("hi")),
            resources=[Resource("catalog://card", "card", read)],
        )

        async with connect(server) as session:
            result = await session.read_resource("catalog://card")

        assert [c.model_dump() for c in result.contents] == [IsPartialDict({"text": "mcp=True"})]

    async def test_resource_listing_resolves_request_scoped_metadata(self) -> None:
        async def provider(access: object) -> AskContext:
            return AskContext(variables={"tenant": "North catalog", "kind": "text/markdown"})

        server = MCPServer(
            Agent("g", config=TestConfig("hi")),
            resources=[
                Resource(
                    "catalog://card",
                    "card",
                    lambda: "body",
                    title=Variable("tenant"),
                    mime_type=Variable("kind"),
                )
            ],
            context_provider=provider,
        )

        async with connect(server) as session:
            listed = await session.list_resources()
            read = await session.read_resource("catalog://card")

        assert [r.model_dump() for r in listed.resources] == [
            IsPartialDict({"title": "North catalog", "mime_type": "text/markdown"})
        ]
        # The read result carries the resolved value too, not the Variable.
        assert [c.model_dump() for c in read.contents] == [IsPartialDict({"mime_type": "text/markdown"})]

    async def test_tool_listing_resolves_request_scoped_metadata(self) -> None:
        @mcp_tool(title=Variable("tool_title"), meta={"tenant": Variable("tenant")})
        async def read_scope() -> str:
            """Read request-scoped data."""
            return "ok"

        async def provider(access: object) -> AskContext:
            return AskContext(variables={"tenant": "north", "tool_title": "North catalog"})

        server = MCPServer(Agent("g", config=TestConfig("hi")), tools=[read_scope], context_provider=provider)

        async with connect(server) as session:
            result = await session.list_tools()

        listed = next(t for t in result.tools if t.name == "read_scope")
        assert listed.model_dump() == IsPartialDict({"title": "North catalog", "meta": {"tenant": "north"}})

    async def test_custom_tools_resolve_request_scoped_values(self) -> None:
        @mcp_tool
        async def read_scope(
            tenant: Annotated[str, Variable("tenant")],
            catalog: Annotated[dict[str, str], Inject("catalog")],
            ctx: MCPRequestContext,
        ) -> str:
            """Read request-scoped data."""
            return f"{tenant}:{catalog['sku']}:{ctx.session is not None}"

        async def provider(access: object) -> AskContext:
            return AskContext(variables={"tenant": "north"}, dependencies={"catalog": {"sku": "mug"}})

        server = MCPServer(Agent("g", config=TestConfig("hi")), tools=[read_scope], context_provider=provider)

        async with connect(server) as session:
            result = await session.call_tool("read_scope", {})

        assert text_of(result) == "north:mug:True"
