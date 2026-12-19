# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Any

import pytest
from mcp.client.extension import advertise
from mcp.types import CallToolResult, DiscoverResult
from mcp_types.methods import serialize_server_result
from mcp_types.version import LATEST_HANDSHAKE_VERSION, LATEST_MODERN_VERSION

from ag2.mcp import MCPServer, mcp_tool
from ag2.mcp.extensions import client_extension
from ag2.mcp.testing import connect, connect_modern
from ag2.mcp.tools import MCPRequestContext

from ._helpers import make_agent, text_of

_ID = "com.example/thing"


@mcp_tool
async def read_thing(ctx: MCPRequestContext) -> str:
    """Report what the client advertised for the example extension."""
    return json.dumps(client_extension(ctx, _ID))


def _handshake_ad(settings: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """What ``connect`` forwards to ``ClientSession(extensions=...)``."""
    return {_ID: settings}


def _reported(result: CallToolResult) -> Any:
    """What ``read_thing`` saw, decoded from its one text block."""
    return json.loads(text_of(result))


async def _discovered(session: Any) -> DiscoverResult:
    """The server's own modern-era capability announcement.

    ``connect_modern`` adopts a synthesized handshake (the modern era has none),
    so the session's cached capabilities are the client's assumption rather than
    the server's statement. ``server/discover`` is what actually asks.
    """
    return DiscoverResult.model_validate(await session.send_discover(LATEST_MODERN_VERSION))


@pytest.mark.asyncio
class TestServerAdvertisesExtensions:
    async def test_modern_client_receives_the_extension_map(self) -> None:
        server = MCPServer(make_agent(), extensions={_ID: {"level": 2}})

        async with connect_modern(server) as session:
            discovered = await _discovered(session)

        assert discovered.capabilities.extensions == {_ID: {"level": 2}}

    async def test_handshake_client_receives_the_extensions_supported_by_the_wire_schema(self) -> None:
        extensions = {_ID: {"level": 2}}
        server = MCPServer(make_agent(), extensions=extensions)
        assert server.server.create_initialization_options().capabilities.extensions == extensions

        # SDK 2.3 drops extensions from initialize; 2.4 carries them. Probe the
        # installed wire schema with a known advertisement, independent of AG2.
        wire = serialize_server_result(
            "initialize",
            LATEST_HANDSHAKE_VERSION,
            {
                "protocolVersion": LATEST_HANDSHAKE_VERSION,
                "serverInfo": {"name": "probe", "version": "1"},
                "capabilities": {"extensions": extensions},
            },
        )

        async with connect(server) as session:
            capabilities = session.server_capabilities

        assert capabilities is not None
        assert capabilities.extensions == wire["capabilities"].get("extensions")

    async def test_invalid_identifier_raises_at_construction(self) -> None:
        # A reverse-DNS prefix is mandatory; "thing" has none.
        with pytest.raises(TypeError, match="vendor-prefix/name"):
            MCPServer(make_agent(), extensions={"thing": {}})

    async def test_no_extensions_advertises_nothing(self) -> None:
        async with connect_modern(MCPServer(make_agent())) as session:
            discovered = await _discovered(session)

        assert discovered.capabilities.extensions is None


@pytest.mark.asyncio
class TestServerReadsClientExtensions:
    async def test_handshake_client_advertisement_is_readable(self) -> None:
        server = MCPServer(make_agent(), tools=[read_thing])

        async with connect(server, extensions=_handshake_ad({"level": 1})) as session:
            result = await session.call_tool("read_thing", {})

        assert _reported(result) == {"level": 1}

    async def test_modern_client_advertisement_is_readable(self) -> None:
        server = MCPServer(make_agent(), tools=[read_thing])

        async with connect_modern(server, extensions=[advertise(_ID, {"level": 1})]) as session:
            result = await session.call_tool("read_thing", {})

        assert _reported(result) == {"level": 1}

    async def test_empty_settings_are_distinguishable_from_no_advertisement(self) -> None:
        server = MCPServer(make_agent(), tools=[read_thing])

        async with connect(server, extensions=_handshake_ad({})) as session:
            supported = await session.call_tool("read_thing", {})
        async with connect(server) as session:
            silent = await session.call_tool("read_thing", {})

        assert _reported(supported) == {}
        assert _reported(silent) is None

    async def test_reading_outside_a_request_yields_none(self) -> None:
        assert client_extension(None, _ID) is None
