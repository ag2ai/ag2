# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from mcp import types
from mcp.shared.exceptions import MCPError

from ag2.mcp import MCPServer, Resource, ResourceTemplate
from ag2.mcp.testing import connect, connect_modern

from ._helpers import Connector, greeter, server_capabilities


async def read_config(limit: int = 5) -> str:
    # The request context must not bind to a defaulted reader parameter.
    return f"limit={limit}"


async def read_weather(variables: dict[str, str]) -> str:
    return f"sunny in {variables['city']}"


@pytest.mark.asyncio
@pytest.mark.parametrize("connect_client", [connect, connect_modern], ids=["handshake", "modern"])
class TestResources:
    @pytest.mark.parametrize("enabled", [False, True])
    async def test_advertises_resources_only_when_configured(self, connect_client: Connector, enabled: bool) -> None:
        resources = [Resource("config://app", "app", read_config)] if enabled else []
        async with connect_client(MCPServer(greeter(), resources=resources)) as session:
            capabilities = await server_capabilities(session)

        expected = types.ResourcesCapability(subscribe=False, listChanged=False) if enabled else None
        assert capabilities.resources == expected

    async def test_static_resource_without_templates(self, connect_client: Connector) -> None:
        uri = "config://app"
        server = MCPServer(greeter(), resources=[Resource(uri, "app", read_config)])

        async with connect_client(server, raise_exceptions=False) as session:
            listed = await session.list_resources()
            result = await session.read_resource(uri)
            with pytest.raises(MCPError) as caught:
                await session.list_resource_templates()

        assert listed.resources == [types.Resource(uri=uri, name="app")]
        assert result.contents == [types.TextResourceContents(uri=uri, mimeType="text/plain", text="limit=5")]
        assert caught.value.error == types.ErrorData(
            code=types.METHOD_NOT_FOUND, message="Method not found", data="resources/templates/list"
        )

    @pytest.mark.parametrize("mime_type", [None, "image/png"])
    async def test_binary_resource_is_base64_encoded(self, connect_client: Connector, mime_type: str | None) -> None:
        uri = "files:///image"
        resource = Resource(uri, "image", lambda: b"\x00\xff", mime_type=mime_type)
        async with connect_client(MCPServer(greeter(), resources=[resource])) as session:
            result = await session.read_resource(uri)

        assert result.contents == [
            types.BlobResourceContents(uri=uri, mimeType=mime_type or "application/octet-stream", blob="AP8=")
        ]

    async def test_lists_resource_templates(self, connect_client: Connector) -> None:
        template = ResourceTemplate("weather://{city}", "weather", read_weather)
        server = MCPServer(greeter(), resource_templates=[template])

        async with connect_client(server) as session:
            listed = await session.list_resource_templates()

        assert listed.resource_templates == [types.ResourceTemplate(uriTemplate="weather://{city}", name="weather")]

    @pytest.mark.parametrize(
        ("uri", "text"),
        [
            ("weather://London", "sunny in London"),
            ("weather://New%20York", "sunny in New York"),
            ("weather://San%20Diego", "cached"),
        ],
    )
    async def test_exact_uri_precedes_decoded_template(self, connect_client: Connector, uri: str, text: str) -> None:
        server = MCPServer(
            greeter(),
            resources=[Resource("weather://San%20Diego", "exact", lambda: "cached")],
            resource_templates=[ResourceTemplate("weather://{city}", "weather", read_weather)],
        )

        async with connect_client(server) as session:
            result = await session.read_resource(uri)

        assert result.contents == [types.TextResourceContents(uri=uri, mimeType="text/plain", text=text)]

    @pytest.mark.parametrize(
        ("uri_template", "uri", "relative_path"),
        [
            ("files:///{path}", "files:///readme.txt", "readme.txt"),
            ("files:///{path}", "files:///hello%20world.txt", "hello world.txt"),
            ("files:///{path}", "files:///%E6%8A%A5%E5%91%8A.txt", "报告.txt"),
            ("files:///{path}", "files:///a+b.txt", "a+b.txt"),
            ("files:///{path}", "files:///a%2Bb.txt", "a+b.txt"),
            ("files:///{path}", "files:///literal%2520name.txt", "literal%20name.txt"),
            ("files:///{+path}", "files:///a/b/c.txt", "a/b/c.txt"),
            ("files:///{+path}", "files:///nested%2Freport.txt", "nested/report.txt"),
            ("files:///{+path}", "files:///nested/hello%20world.txt", "nested/hello world.txt"),
            ("files:///{+path}", "files:///nested/%E6%8A%A5%E5%91%8A.txt", "nested/报告.txt"),
            ("files:///{+path}", "files:///literal%2520name.txt", "literal%20name.txt"),
            ("files:///my%20files/{path}", "files:///my%20files/hello%20world.txt", "hello world.txt"),
        ],
    )
    async def test_reads_file_from_template(
        self, connect_client: Connector, tmp_path: Path, uri_template: str, uri: str, relative_path: str
    ) -> None:
        content = f"Read {relative_path}"
        resource_path = tmp_path / relative_path
        resource_path.parent.mkdir(parents=True, exist_ok=True)
        resource_path.write_text(content, encoding="utf-8")
        template = ResourceTemplate(uri_template, "file", lambda v: (tmp_path / v["path"]).read_text(encoding="utf-8"))
        server = MCPServer(greeter(), resource_templates=[template])

        async with connect_client(server) as session:
            result = await session.read_resource(uri)

        assert result.contents == [types.TextResourceContents(uri=uri, mimeType="text/plain", text=content)]

    @pytest.mark.parametrize(
        "uri",
        [
            "nope://x",
            "files:///a/b",
            "files:///nested%2Freport.txt",
            "files:///%2E%2E%2Fsecret.txt",
            "files:///calf%E9.txt",
        ],
        ids=["unknown", "slash", "encoded-slash", "encoded-traversal", "invalid-utf8"],
    )
    async def test_no_match_for_single_segment_template(self, connect_client: Connector, uri: str) -> None:
        template = ResourceTemplate("files:///{path}", "file", lambda v: v["path"])
        server = MCPServer(greeter(), resource_templates=[template])

        async with connect_client(server, raise_exceptions=False) as session:
            with pytest.raises(MCPError) as caught:
                await session.read_resource(uri)

        assert caught.value.error == types.ErrorData(
            code=types.INVALID_PARAMS, message=f"No resource matches URI '{uri}'.", data={"uri": uri}
        )
