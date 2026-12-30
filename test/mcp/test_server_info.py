# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import importlib.metadata
from typing import assert_type

import pytest
from dirty_equals import IsPartialDict
from mcp.server import CacheHint
from mcp.types import Implementation
from mcp_types import CLIENT_CAPABILITIES_META_KEY, PROTOCOL_VERSION_META_KEY
from mcp_types.version import LATEST_MODERN_VERSION

from ag2 import Agent
from ag2.mcp import MCPServer, build_ask_tool
from ag2.mcp.testing import connect, serve
from ag2.testing import TestConfig

from ._helpers import JSON_HEADERS, Weather


def test_server_exposes_agent() -> None:
    agent = Agent("greeter", config=TestConfig("hi"))

    server = MCPServer(agent)
    assert_type(server.agent, Agent[str])
    assert server.agent is agent


def test_server_preserves_structured_response_type() -> None:
    agent = Agent("weather", config=TestConfig("hi"), response_schema=Weather)
    server = MCPServer(agent)
    assert_type(server.agent, Agent[Weather])
    assert server.agent is agent


@pytest.mark.asyncio
class TestServerInfo:
    async def test_defaults_do_not_expose_the_system_prompt(self) -> None:
        agent = Agent("greeter", "You are a greeter.", config=TestConfig("hi"))

        async with connect(MCPServer(agent)) as session:
            assert session.server_info == Implementation(name="greeter", version=importlib.metadata.version("ag2"))
            assert session.instructions is None

    async def test_overrides(self) -> None:
        agent = Agent("greeter", "You are a greeter.", config=TestConfig("hi"))

        server = MCPServer(
            agent,
            name="custom",
            version="2.0.0",
            title="Greeter",
            description="Answers greetings.",
            instructions="override",
            website_url="https://example.com",
        )

        async with connect(server) as session:
            assert session.server_info == Implementation(
                name="custom",
                version="2.0.0",
                title="Greeter",
                description="Answers greetings.",
                websiteUrl="https://example.com",
            )
            assert session.instructions == "override"


class TestCacheHints:
    def test_rejects_uncacheable_method(self) -> None:
        agent = Agent("greeter", config=TestConfig("hi"))

        with pytest.raises(ValueError, match="cacheable"):
            # The key set is closed for type-checked callers; the runtime gate is
            # for maps that arrive untyped (e.g. deserialized from config).
            MCPServer(agent, cache_hints={"tools/call": CacheHint(ttl_ms=1000)})  # type: ignore[dict-item]

    @pytest.mark.asyncio
    async def test_fills_list_tools_freshness(self) -> None:
        # Freshness hints are a 2026-07-28 surface: handshake-era serialization
        # drops ttlMs/cacheScope, so this goes over the modern per-request path.
        app = MCPServer(
            Agent("greeter", config=TestConfig("hi")),
            json_response=True,
            cache_hints={"tools/list": CacheHint(ttl_ms=60_000, scope="public")},
        )

        headers = {**JSON_HEADERS, "MCP-Protocol-Version": LATEST_MODERN_VERSION, "MCP-Method": "tools/list"}
        meta = {PROTOCOL_VERSION_META_KEY: LATEST_MODERN_VERSION, CLIENT_CAPABILITIES_META_KEY: {}}
        request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": meta}}
        async with serve(app) as client:
            response = await client.post("/mcp", headers=headers, json=request)

        assert response.status_code == 200
        assert response.json()["result"] == IsPartialDict({
            "tools": [IsPartialDict({"name": "ask"})],
            "ttlMs": 60_000,
            "cacheScope": "public",
        })


class TestAskTool:
    def test_input_schema(self) -> None:
        agent = Agent("greeter", config=TestConfig("hi"))

        tool = build_ask_tool(agent)

        assert tool.name == "ask"
        assert tool.input_schema["required"] == ["message"]
        assert set(tool.input_schema["properties"]) == {"message", "context"}

    def test_custom_tool_name_and_description(self) -> None:
        agent = Agent("greeter", config=TestConfig("hi"))

        tool = build_ask_tool(agent, tool_name="chat", tool_description="Talk to me")

        assert tool.name == "chat"
        assert tool.description == "Talk to me"

    def test_no_output_schema_without_response_schema(self) -> None:
        agent = Agent("greeter", config=TestConfig("hi"))

        tool = build_ask_tool(agent, response_schema=agent.response_schema)

        assert tool.output_schema is None

    @pytest.mark.asyncio
    async def test_output_schema_from_response_schema(self) -> None:
        agent = Agent("weather", config=TestConfig("hi"), response_schema=Weather)

        tool = build_ask_tool(agent, response_schema=agent.response_schema)

        async with connect(MCPServer(agent, sessions=False)) as session:
            listed = await session.list_tools()

        assert listed.tools == [tool]
        assert tool.output_schema is not None
        assert tool.output_schema["type"] == "object"
        assert set(tool.output_schema["properties"]) == {"city", "temp_c"}
