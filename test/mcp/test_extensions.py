# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from mcp.client.extension import advertise

from ag2.mcp import MCPServer, mcp_tool
from ag2.mcp.extensions import client_extension
from ag2.mcp.testing import connect, connect_modern
from ag2.mcp.tools import MCPRequestContext

from ._helpers import Connector, make_agent, server_capabilities, text_of

_ID = "com.example/thing"


@mcp_tool
async def read_thing(ctx: MCPRequestContext) -> str:
    """Report what the client advertised for the example extension."""
    return json.dumps(client_extension(ctx, _ID))


@pytest.mark.asyncio
@pytest.mark.parametrize("connector", [connect, connect_modern], ids=["handshake", "modern"])
@pytest.mark.parametrize("enabled", [False, True])
async def test_server_advertises_configured_extensions(connector: Connector, enabled: bool) -> None:
    extensions = {_ID: {"level": 2}} if enabled else None
    async with connector(MCPServer(make_agent(), extensions=extensions)) as session:
        capabilities = await server_capabilities(session)

    assert capabilities.extensions == extensions


def test_invalid_identifier_raises_at_construction() -> None:
    with pytest.raises(TypeError, match="vendor-prefix/name"):
        MCPServer(make_agent(), extensions={"thing": {}})


@pytest.mark.asyncio
class TestServerReadsClientExtensions:
    async def test_handshake_client_advertisement_is_readable(self) -> None:
        server = MCPServer(make_agent(), tools=[read_thing])

        async with connect(server, extensions={_ID: {"level": 1}}) as session:
            result = await session.call_tool("read_thing", {})

        assert json.loads(text_of(result)) == {"level": 1}

    async def test_modern_client_advertisement_is_readable(self) -> None:
        server = MCPServer(make_agent(), tools=[read_thing])

        async with connect_modern(server, extensions=[advertise(_ID, {"level": 1})]) as session:
            result = await session.call_tool("read_thing", {})

        assert json.loads(text_of(result)) == {"level": 1}

    async def test_empty_settings_are_distinguishable_from_no_advertisement(self) -> None:
        server = MCPServer(make_agent(), tools=[read_thing])

        async with connect(server, extensions={_ID: {}}) as session:
            supported = await session.call_tool("read_thing", {})
        async with connect(server) as session:
            silent = await session.call_tool("read_thing", {})

        assert json.loads(text_of(supported)) == {}
        assert json.loads(text_of(silent)) is None

    async def test_reading_outside_a_request_yields_none(self) -> None:
        assert client_extension(None, _ID) is None
