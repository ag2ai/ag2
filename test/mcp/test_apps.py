# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""MCP Apps: an agent serving an interactive document.

Everything here drives a real :class:`~ag2.mcp.MCPServer` through the real
protocol and asserts on what crosses the wire — the tool list a client receives,
the document it reads, the result it gets back. The one unavoidable exception is
:meth:`~ag2.mcp.apps.MCPApp.runtime_script`, which is a string as far as Python is
concerned; what it does in a browser is not reachable from this suite and no
attempt is made to fake it.
"""

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import pytest
from dirty_equals import IsPartialDict
from mcp.client.extension import advertise
from mcp.server.apps import APP_MIME_TYPE, EXTENSION_ID, ResourceCsp, ResourcePermissions
from mcp.shared.exceptions import MCPError
from mcp.types import INTERNAL_ERROR, CallToolResult, DiscoverResult, ErrorData, TextContent, TextResourceContents
from mcp_types.version import LATEST_MODERN_VERSION

from ag2 import Agent, Inject, Variable
from ag2.mcp import (
    AppSandbox,
    MCPApp,
    MCPFunctionTool,
    MCPRequestContext,
    MCPServer,
    client_supports_apps,
    mcp_tool,
)
from ag2.mcp.apps import TOOL_META_KEY
from ag2.mcp.errors import (
    MCPAppFrozenError,
    MCPAppURIError,
    MCPDuplicateAppURIError,
    MCPServerError,
    MCPToolNameConflictError,
)
from ag2.mcp.executor import AskContext
from ag2.mcp.testing import connect, connect_modern

from ._helpers import make_agent, text_of, tool_named

CARD = "<html><head><title>Card</title></head><body><div id='card'></div></body></html>"

# A document written against the upstream SDK, loading it from a CDN.
UPSTREAM_CARD = """<html><head><title>Card</title></head><body><div id="card"></div>
<script type="module">
  import { App } from "https://unpkg.com/@modelcontextprotocol/ext-apps@2/app-with-deps";
  const app = new App({ name: "Product card", version: "1.0.0" });
  app.ontoolresult = (result) => { document.getElementById("card").textContent = result.structuredContent.name; };
  await app.connect();
</script></body></html>"""

# The same document after a bundler inlined the SDK: the package name is gone,
# the handshake's method name is not.
BUNDLED_CARD = """<html><head><script>var M={initialize:"ui/initialize"};/* … */</script></head>
<body><div id="card"></div></body></html>"""

# What an MCP Apps client advertises: the extension, listing the one MIME type a
# ``ui://`` document is ever served under.
_UI_AD = {EXTENSION_ID: {"mimeTypes": [APP_MIME_TYPE]}}


@dataclass
class Item:
    name: str
    price: int

    def __str__(self) -> str:
        return f"{self.name} costs {self.price}."


def _card_app(content: Any = CARD, **kwargs: Any) -> MCPApp:
    """An app with one tool, built fresh so each test owns its own tool list."""
    app = MCPApp("ui://shop/card", content, **kwargs)

    @app.tool
    async def show_item(item_id: str) -> Item:
        """Show a product card."""
        return Item(name=item_id, price=10)

    return app


def _app_info_in(served: str) -> dict[str, str]:
    """The ``appInfo`` the runtime in ``served`` sends the host in ``ui/initialize``."""
    match = re.search(r"appInfo: (\{.*?\}),", served)
    assert match is not None, "no ag2ui runtime in the document"
    app_info: dict[str, str] = json.loads(match.group(1))
    return app_info


async def _served_card(server: MCPServer) -> str:
    """The body a client reads at ``ui://shop/card``."""
    async with connect(server) as session:
        read = await session.read_resource("ui://shop/card")
    return _body(read.contents[0])


def _body(contents: Any) -> str:
    assert isinstance(contents, TextResourceContents)
    return contents.text


@pytest.mark.asyncio
class TestTheBinding:
    async def test_a_tool_advertises_the_documents_uri(self) -> None:
        server = MCPServer(make_agent(), apps=[_card_app()])

        async with connect(server, extensions=_UI_AD) as session:
            listed = await session.list_tools()

        assert tool_named(listed, "show_item").meta == {"ui": {"resourceUri": "ui://shop/card"}}

    async def test_several_tools_on_one_app_all_carry_it(self) -> None:
        app = MCPApp("ui://shop/card", CARD)

        @app.tool
        async def render() -> Item:
            """Render the card."""
            return Item("a", 1)

        @app.tool(visibility=["app"])
        async def refresh() -> Item:
            """Refresh the card in place."""
            return Item("b", 2)

        async with connect(MCPServer(make_agent(), apps=[app]), extensions=_UI_AD) as session:
            listed = await session.list_tools()

        assert tool_named(listed, "render").meta == {"ui": {"resourceUri": "ui://shop/card"}}
        assert tool_named(listed, "refresh").meta == {"ui": {"resourceUri": "ui://shop/card", "visibility": ["app"]}}

    async def test_authors_own_meta_travels_alongside_the_binding(self) -> None:
        app = MCPApp("ui://shop/card", CARD)

        @app.tool(meta={"com.example/hint": "left"})
        async def render() -> Item:
            """Render the card."""
            return Item("a", 1)

        async with connect(MCPServer(make_agent(), apps=[app]), extensions=_UI_AD) as session:
            listed = await session.list_tools()

        assert tool_named(listed, "render").meta == {
            "com.example/hint": "left",
            "ui": {"resourceUri": "ui://shop/card"},
        }

    async def test_a_ui_meta_key_is_refused(self) -> None:
        app = MCPApp("ui://shop/card", CARD)

        with pytest.raises(ValueError, match="owns _meta"):

            @app.tool(meta={"ui": {"resourceUri": "ui://somewhere/else"}})
            async def render() -> Item:
                """Render the card."""
                return Item("a", 1)


@pytest.mark.asyncio
class TestTheDocument:
    async def test_it_is_read_with_the_required_mime_type(self) -> None:
        server = MCPServer(make_agent(), apps=[_card_app(inject_runtime=False)])

        async with connect(server) as session:
            read = await session.read_resource("ui://shop/card")

        assert read.contents[0].mime_type == APP_MIME_TYPE
        assert _body(read.contents[0]) == CARD

    async def test_it_is_hidden_from_the_listing_by_default(self) -> None:
        server = MCPServer(make_agent(), apps=[_card_app()])

        async with connect(server) as session:
            listed = await session.list_resources()
            read = await session.read_resource("ui://shop/card")

        assert [str(r.uri) for r in listed.resources] == []
        # Hidden from browsing, still readable by URI — which is how a host gets it.
        assert _body(read.contents[0])

    async def test_it_is_listed_when_the_app_asks(self) -> None:
        server = MCPServer(make_agent(), apps=[_card_app(listed=True)])

        async with connect(server) as session:
            listed = await session.list_resources()

        assert [str(r.uri) for r in listed.resources] == ["ui://shop/card"]

    async def test_a_callable_body_is_invoked_per_read(self) -> None:
        reads = []

        def body() -> str:
            reads.append(1)
            return f"<p>read {len(reads)}</p>"

        server = MCPServer(make_agent(), apps=[_card_app(body)])

        async with connect(server) as session:
            first = await session.read_resource("ui://shop/card")
            second = await session.read_resource("ui://shop/card")

        assert "read 1" in _body(first.contents[0])
        assert "read 2" in _body(second.contents[0])

    async def test_an_async_callable_body_is_awaited(self) -> None:
        async def body() -> str:
            return "<p>async</p>"

        server = MCPServer(make_agent(), apps=[_card_app(body)])

        async with connect(server) as session:
            read = await session.read_resource("ui://shop/card")

        assert "async" in _body(read.contents[0])

    async def test_a_string_body_is_never_treated_as_a_path(self) -> None:
        server = MCPServer(make_agent(), apps=[_card_app("missing.html", inject_runtime=False)])

        async with connect(server) as session:
            read = await session.read_resource("ui://shop/card")

        assert _body(read.contents[0]) == "missing.html"

    async def test_a_pathlike_body_is_reread_per_request(self, tmp_path: Path) -> None:
        document = tmp_path / "card.html"
        document.write_text("<p>first</p>")
        server = MCPServer(make_agent(), apps=[_card_app(document, inject_runtime=False)])

        async with connect(server) as session:
            first = await session.read_resource("ui://shop/card")
            document.write_text("<p>second</p>")
            second = await session.read_resource("ui://shop/card")

        assert _body(first.contents[0]) == "<p>first</p>"
        assert _body(second.contents[0]) == "<p>second</p>"

    async def test_a_pathlike_body_is_read_as_utf8(self, tmp_path: Path) -> None:
        document = tmp_path / "card.html"
        document.write_bytes("<p>café – 日本語</p>".encode())
        server = MCPServer(make_agent(), apps=[_card_app(document, inject_runtime=False)])

        async with connect(server) as session:
            read = await session.read_resource("ui://shop/card")

        assert _body(read.contents[0]) == "<p>café – 日本語</p>"

    async def test_a_pathlike_body_saved_with_a_bom_is_served_without_it(self, tmp_path: Path) -> None:
        document = tmp_path / "card.html"
        document.write_bytes("\ufeff<p>café</p>".encode())
        server = MCPServer(make_agent(), apps=[_card_app(document, inject_runtime=False)])

        async with connect(server) as session:
            read = await session.read_resource("ui://shop/card")

        assert _body(read.contents[0]) == "<p>café</p>"

    async def test_a_non_utf8_pathlike_body_fails_on_read(self, tmp_path: Path) -> None:
        document = tmp_path / "card.html"
        document.write_bytes(b"<p>calf\xe9</p>")
        server = MCPServer(make_agent(), apps=[_card_app(document, inject_runtime=False)])

        async with connect(server, raise_exceptions=False) as session:
            with pytest.raises(MCPError) as caught:
                await session.read_resource("ui://shop/card")

        assert caught.value.error == ErrorData(
            code=INTERNAL_ERROR, message="Could not read MCP app document: not valid UTF-8."
        )

    async def test_a_missing_pathlike_body_fails_on_read(self, tmp_path: Path) -> None:
        server = MCPServer(make_agent(), apps=[_card_app(tmp_path / "missing.html")])

        async with connect(server, raise_exceptions=False) as session:
            with pytest.raises(MCPError) as caught:
                await session.read_resource("ui://shop/card")

        assert caught.value.error == ErrorData(
            code=INTERNAL_ERROR, message="Could not read MCP app document: file not found."
        )

    async def test_a_variable_body_is_resolved_per_request(self) -> None:
        bodies = iter(["<p>north</p>", "<p>south</p>"])

        async def provider(access: object) -> AskContext:
            return AskContext(variables={"card": next(bodies)})

        app = _card_app(Variable("card"), inject_runtime=False)
        server = MCPServer(make_agent(), apps=[app], context_provider=provider)

        async with connect(server) as session:
            first = await session.read_resource("ui://shop/card")
            second = await session.read_resource("ui://shop/card")

        # Each read is its own request, so each one calls the provider again.
        assert _body(first.contents[0]) == "<p>north</p>"
        assert _body(second.contents[0]) == "<p>south</p>"

    async def test_a_content_provider_returning_a_non_string_fails_on_read(self) -> None:
        server = MCPServer(make_agent(), apps=[_card_app(lambda: 42)])

        async with connect(server, raise_exceptions=False) as session:
            with pytest.raises(MCPError) as caught:
                await session.read_resource("ui://shop/card")

        assert caught.value.error == ErrorData(
            code=INTERNAL_ERROR, message="MCP app content provider returned int; expected str."
        )

    async def test_a_variable_body_resolving_to_an_unsupported_type_fails_on_read(self) -> None:
        async def provider(access: object) -> AskContext:
            return AskContext(variables={"card": 42})

        server = MCPServer(make_agent(), apps=[_card_app(Variable("card"))], context_provider=provider)

        async with connect(server, raise_exceptions=False) as session:
            with pytest.raises(MCPError) as caught:
                await session.read_resource("ui://shop/card")

        assert caught.value.error == ErrorData(
            code=INTERNAL_ERROR, message="MCP app content resolved to int; expected str, path-like, or callable."
        )

    async def test_a_content_provider_that_raises_does_not_expose_internal_details(self) -> None:
        def unavailable() -> str:
            raise RuntimeError("bundle store offline: token=private")

        server = MCPServer(make_agent(), apps=[_card_app(unavailable)])

        async with connect(server, raise_exceptions=False) as session:
            with pytest.raises(MCPError) as caught:
                await session.read_resource("ui://shop/card")

        assert caught.value.error == ErrorData(code=INTERNAL_ERROR, message="Internal server error")

    async def test_a_provider_can_send_an_explicit_protocol_error(self) -> None:
        def unavailable() -> str:
            raise MCPError(code=INTERNAL_ERROR, message="Document temporarily unavailable.")

        async with connect(MCPServer(make_agent(), apps=[_card_app(unavailable)])) as session:
            with pytest.raises(MCPError) as caught:
                await session.read_resource("ui://shop/card")

        assert caught.value.error == ErrorData(code=INTERNAL_ERROR, message="Document temporarily unavailable.")

    async def test_a_missing_body_variable_fails_on_read(self) -> None:
        async def provider(access: object) -> AskContext:
            return AskContext(variables={"other": "x"})

        server = MCPServer(make_agent(), apps=[_card_app(Variable("card"))], context_provider=provider)

        async with connect(server, raise_exceptions=False) as session:
            with pytest.raises(MCPError) as caught:
                await session.read_resource("ui://shop/card")

        assert caught.value.error == ErrorData(code=INTERNAL_ERROR, message="Internal server error")

    async def test_sandbox_policy_reaches_the_documents_meta(self) -> None:
        app = _card_app(
            csp=ResourceCsp(connect_domains=["https://api.example.com"]),
            permissions=ResourcePermissions(camera={}),
            domain="https://shop.example.com",
            prefers_border=True,
        )

        async with connect(MCPServer(make_agent(), apps=[app])) as session:
            read = await session.read_resource("ui://shop/card")

        assert read.contents[0].meta == {
            "ui": {
                "csp": {"connectDomains": ["https://api.example.com"]},
                "permissions": {"camera": {}},
                "domain": "https://shop.example.com",
                "prefersBorder": True,
            }
        }

    async def test_document_options_resolve_request_scoped_variables(self) -> None:
        async def provider(access: object) -> AskContext:
            return AskContext(
                variables={
                    "domain": "https://tenant.example.com",
                    "border": True,
                    "inject": False,
                    "title": "Tenant card",
                    "rev": 7,
                }
            )

        app = _card_app(
            inject_runtime=Variable("inject"),
            title=Variable("title"),
            sandbox=AppSandbox(domain=Variable("domain")),
            prefers_border=Variable("border"),
            meta={"com.example/rev": Variable("rev")},
            listed=True,
        )

        async with connect(MCPServer(make_agent(), apps=[app], context_provider=provider)) as session:
            listed = await session.list_resources()
            read = await session.read_resource("ui://shop/card")

        assert [r.model_dump() for r in listed.resources] == [IsPartialDict({"title": "Tenant card"})]
        assert _body(read.contents[0]) == CARD
        assert read.contents[0].meta == {
            "com.example/rev": 7,
            "ui": {"domain": "https://tenant.example.com", "prefersBorder": True},
        }

    async def test_raw_meta_passes_through_alongside_the_policy(self) -> None:
        app = _card_app(prefers_border=False, meta={"com.example/rev": 3})

        async with connect(MCPServer(make_agent(), apps=[app])) as session:
            read = await session.read_resource("ui://shop/card")

        assert read.contents[0].meta == {"com.example/rev": 3, "ui": {"prefersBorder": False}}

    async def test_title_and_description_reach_the_listing(self) -> None:
        app = _card_app(listed=True, title="Product card", description="A product card.")

        async with connect(MCPServer(make_agent(), apps=[app])) as session:
            listed = await session.list_resources()

        assert [r.model_dump() for r in listed.resources] == [
            IsPartialDict({"title": "Product card", "description": "A product card."})
        ]

    async def test_a_non_ui_uri_raises_at_construction(self) -> None:
        with pytest.raises(MCPAppURIError, match="ui://"):
            MCPApp("https://shop/card", CARD)

    async def test_two_apps_sharing_a_uri_raise_at_construction(self) -> None:
        with pytest.raises(MCPDuplicateAppURIError, match="ui://shop/card"):
            MCPServer(make_agent(), apps=[_card_app(), _card_app()])

    async def test_a_path_like_string_body_warns_to_use_a_path(self, caplog: pytest.LogCaptureFixture) -> None:
        server = MCPServer(make_agent(), apps=[_card_app("card.html")])

        with caplog.at_level(logging.WARNING, logger="ag2.mcp.apps"):
            async with connect(server) as session:
                await session.read_resource("ui://shop/card")

        [record] = [r for r in caplog.records if r.name == "ag2.mcp.apps"]
        assert "Path('card.html')" in record.getMessage()

    async def test_a_markup_body_never_warns(self, caplog: pytest.LogCaptureFixture) -> None:
        server = MCPServer(make_agent(), apps=[_card_app("<a href='x.html'>x.html</a>")])

        with caplog.at_level(logging.WARNING, logger="ag2.mcp.apps"):
            async with connect(server) as session:
                await session.read_resource("ui://shop/card")

        assert [r for r in caplog.records if r.name == "ag2.mcp.apps"] == []


@pytest.mark.asyncio
class TestTheRuntime:
    async def test_a_served_document_carries_it_by_default(self) -> None:
        server = MCPServer(make_agent(), apps=[_card_app()])

        async with connect(server) as session:
            read = await session.read_resource("ui://shop/card")

        assert "window.ag2ui" in _body(read.contents[0])

    async def test_the_text_exposed_is_the_text_injected(self) -> None:
        app = _card_app()
        server = MCPServer(make_agent(), apps=[app])

        async with connect(server) as session:
            read = await session.read_resource("ui://shop/card")

        assert app.runtime_script() in _body(read.contents[0])

    async def test_it_runs_before_the_authors_own_script(self) -> None:
        app = _card_app()
        server = MCPServer(make_agent(), apps=[app])

        async with connect(server) as session:
            served = _body((await session.read_resource("ui://shop/card")).contents[0])

        # Injected inside <head>, so a script later in the document may call it.
        assert served.index("window.ag2ui") < served.index("<body>")

    async def test_it_lands_inside_a_head_tag_carrying_attributes(self) -> None:
        app = MCPApp(
            "ui://shop/card",
            '<html><head\n  lang="en"><title>Card</title></head><body></body></html>',
        )
        server = MCPServer(make_agent(), apps=[app])

        async with connect(server) as session:
            served = _body((await session.read_resource("ui://shop/card")).contents[0])

        # Inside <head>, not wedged between <html> and it.
        assert served.index("window.ag2ui") > served.index('lang="en"')
        assert served.index("window.ag2ui") < served.index("<title>")

    async def test_it_lands_after_the_html_tag_when_there_is_no_head(self) -> None:
        app = MCPApp("ui://shop/card", "<html><body><div id='card'></div></body></html>")
        server = MCPServer(make_agent(), apps=[app])

        async with connect(server) as session:
            served = _body((await session.read_resource("ui://shop/card")).contents[0])

        assert served == "<html>" + app.runtime_script() + "<body><div id='card'></div></body></html>"

    async def test_a_fragment_gets_it_at_the_front(self) -> None:
        app = MCPApp("ui://shop/card", "<div id='card'></div>")
        server = MCPServer(make_agent(), apps=[app])

        async with connect(server) as session:
            served = _body((await session.read_resource("ui://shop/card")).contents[0])

        assert served == app.runtime_script() + "<div id='card'></div>"

    async def test_inject_runtime_off_leaves_the_document_byte_for_byte(self) -> None:
        server = MCPServer(make_agent(), apps=[_card_app(inject_runtime=False)])

        async with connect(server) as session:
            read = await session.read_resource("ui://shop/card")

        assert _body(read.contents[0]) == CARD

    async def test_it_makes_no_network_call_and_constructs_no_function(self) -> None:
        # The specification's CSP gives a document no network access unless the app
        # declared connect domains, and forbids eval / dynamic function construction.
        script = _card_app().runtime_script()

        for forbidden in ("eval(", "new Function", "fetch(", "XMLHttpRequest", "WebSocket", "import("):
            assert forbidden not in script

    async def test_it_announces_the_dialect_revision(self) -> None:
        # ``ui/initialize`` params require protocolVersion; without it the handshake
        # fails validation at the host and every later message is discarded.
        script = _card_app().runtime_script()

        assert '"ui/initialize"' in script
        assert 'protocolVersion: "2026-01-26"' in script

    async def test_it_cannot_be_closed_by_the_apps_own_name(self) -> None:
        app = MCPApp("ui://x/y", "<p>hi</p>", name="</script><script>alert(1)</script>")

        assert "</script><script>" not in app.runtime_script()

    async def test_a_document_that_places_it_itself_does_not_get_it_twice(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        placed = "<html><head>" + MCPApp("ui://shop/card", CARD).runtime_script() + "</head><body></body></html>"
        server = MCPServer(make_agent(), apps=[_card_app(placed)])

        with caplog.at_level(logging.WARNING, logger="ag2.mcp.apps"):
            async with connect(server) as session:
                read = await session.read_resource("ui://shop/card")

        assert _body(read.contents[0]) == placed
        assert caplog.text == ""


@pytest.mark.asyncio
class TestTheNameItIntroducesItselfBy:
    async def test_it_is_the_uri_path_displayed_as_the_documents_title(self) -> None:
        app = MCPApp("ui://shop/card", "<div id='card'></div>", title="Product card")
        server = MCPServer(make_agent(), apps=[app])

        served = await _served_card(server)

        assert _app_info_in(served) == {"name": "shop/card", "version": "1", "title": "Product card"}

    async def test_it_is_a_request_scoped_title_resolved_per_read(self) -> None:
        async def provider(access: object) -> AskContext:
            return AskContext(variables={"tenant": "North shop"})

        app = MCPApp("ui://shop/card", "<div id='card'></div>", title=Variable("tenant"))
        server = MCPServer(make_agent(), apps=[app], context_provider=provider)

        served = await _served_card(server)

        assert _app_info_in(served) == {"name": "shop/card", "version": "1", "title": "North shop"}

    async def test_an_explicit_name_is_kept_even_when_it_is_the_uri(self) -> None:
        app = MCPApp("ui://shop/card", CARD, name="ui://shop/card")

        assert _app_info_in(app.runtime_script()) == {"name": "ui://shop/card", "version": "1"}

    async def test_an_explicit_name_is_kept_beside_the_title(self) -> None:
        app = MCPApp("ui://shop/card", CARD, name="card", title="Product card")

        assert _app_info_in(app.runtime_script()) == {"name": "card", "version": "1", "title": "Product card"}

    async def test_without_a_title_it_is_the_name_alone(self) -> None:
        app = MCPApp("ui://shop/card", CARD, name="card")

        assert _app_info_in(app.runtime_script()) == {"name": "card", "version": "1"}

    async def test_without_either_it_is_the_uri_path(self) -> None:
        assert _app_info_in(MCPApp("ui://shop/card", CARD).runtime_script()) == {"name": "shop/card", "version": "1"}

    async def test_an_empty_title_is_left_out(self) -> None:
        app = MCPApp("ui://shop/card", CARD, title="")

        assert _app_info_in(app.runtime_script()) == {"name": "shop/card", "version": "1"}

    async def test_a_request_scoped_title_outside_a_request_is_left_out(self) -> None:
        app = MCPApp("ui://shop/card", CARD, title=Variable("tenant"))

        assert _app_info_in(app.runtime_script()) == {"name": "shop/card", "version": "1"}


@pytest.mark.asyncio
class TestUpstreamAppSdk:
    async def test_a_document_importing_it_is_served_as_written(self, caplog: pytest.LogCaptureFixture) -> None:
        server = MCPServer(make_agent(), apps=[_card_app(UPSTREAM_CARD)])

        with caplog.at_level(logging.WARNING, logger="ag2.mcp.apps"):
            async with connect(server) as session:
                read = await session.read_resource("ui://shop/card")

        assert _body(read.contents[0]) == UPSTREAM_CARD
        assert caplog.text == ""

    async def test_a_bundle_carrying_its_own_handshake_is_served_as_written(self) -> None:
        server = MCPServer(make_agent(), apps=[_card_app(BUNDLED_CARD)])

        async with connect(server) as session:
            read = await session.read_resource("ui://shop/card")

        assert _body(read.contents[0]) == BUNDLED_CARD

    @pytest.mark.parametrize(
        "body",
        [
            pytest.param(
                '<script src="https://cdn.example.com/npm/@modelcontextprotocol/ext-apps@2/dist/app.js"></script>',
                id="script-src",
            ),
            pytest.param(
                "<script type='module'>import { App } from 'https://esm.sh/@modelcontextprotocol/ext-apps@2';</script>",
                id="single-quoted-import",
            ),
            pytest.param(
                '<script type="module">import{App}from"https://esm.sh/@modelcontextprotocol/ext-apps@2";</script>',
                id="minified-import",
            ),
            pytest.param(
                '<script type="module">const { App } = await import("https://esm.sh/@modelcontextprotocol/ext-apps@2");</script>',
                id="dynamic-import",
            ),
            pytest.param("<script>var M={initialize:'ui/initialize'};</script>", id="single-quoted-method"),
            pytest.param(
                "<script type='module'>const { App } = await import(`https://esm.sh/@modelcontextprotocol/ext-apps@2`);</script>",
                id="template-literal-import",
            ),
            pytest.param(
                '<script type="text/javascript">var M={initialize:"ui/initialize"};</script>', id="javascript-type"
            ),
            pytest.param(
                '<script>var html = "<!-- not a comment -->";</script><script>var M={initialize:"ui/initialize"};</script>',
                id="comment-marker-inside-script",
            ),
            pytest.param(
                "<template><template></template></template><script>var M={initialize:'ui/initialize'};</script>",
                id="after-nested-templates",
            ),
            pytest.param(
                "<script>var slash = /[/]/g; var M={initialize:'ui/initialize'};</script>", id="after-a-regex-literal"
            ),
            pytest.param("<div id='card'></div><script>var M={initialize:'ui/initialize'};", id="unclosed-script"),
            pytest.param(
                '<script type="module">/* see /docs */ '
                'import { App } from "https://unpkg.com/@modelcontextprotocol/ext-apps@2/app-with-deps";</script>',
                id="after-a-comment-with-a-slash",
            ),
            pytest.param(
                "<script>if (ready) /'/.test(name); var M={initialize:'ui/initialize'};</script>",
                id="after-a-regex-literal-following-a-condition",
            ),
            pytest.param(
                "<script>const label = `${open ? `x` : \"`\"}`; var M={initialize:'ui/initialize'};</script>",
                id="after-a-nested-template-literal",
            ),
            pytest.param(
                '<script type="module">const { App } = '
                "await import(`https://esm.sh/@modelcontextprotocol/ext-apps@${version}`);</script>",
                id="template-literal-import-with-a-substitution",
            ),
        ],
    )
    async def test_every_way_of_loading_it_is_served_as_written(self, body: str) -> None:
        server = MCPServer(make_agent(), apps=[_card_app(body)])

        assert await _served_card(server) == body

    @pytest.mark.parametrize(
        "body",
        [
            pytest.param(
                "<p>Unlike @modelcontextprotocol/ext-apps, this card performs the ui/initialize handshake through ag2ui.</p>",
                id="unquoted",
            ),
            pytest.param('<p>Install from "@modelcontextprotocol/ext-apps".</p>', id="quoted-package"),
            pytest.param(
                '<p>Load it with src="https://unpkg.com/@modelcontextprotocol/ext-apps@2/app-with-deps".</p>',
                id="quoted-src",
            ),
            pytest.param('<p>The view sends <code>"ui/initialize"</code> first.</p>', id="quoted-method"),
            pytest.param(
                '<img data-src="https://cdn.example.com/@modelcontextprotocol/ext-apps/logo.png">', id="other-src"
            ),
            pytest.param('<script type="application/json">{"method": "ui/initialize"}</script>', id="data-script"),
            pytest.param(
                '<!-- <script src="https://unpkg.com/@modelcontextprotocol/ext-apps@2/app-with-deps"></script> -->',
                id="commented-out-script",
            ),
            pytest.param(
                "<template><script>var M={initialize:'ui/initialize'};</script></template>", id="template-script"
            ),
            pytest.param(
                "<noscript><script>var M={initialize:'ui/initialize'};</script></noscript>", id="noscript-script"
            ),
            pytest.param(
                "<template><template></template><script>var M={initialize:'ui/initialize'};</script></template>",
                id="script-between-nested-templates",
            ),
            pytest.param(
                '<script type="module">\n'
                '// import { App } from "https://unpkg.com/@modelcontextprotocol/ext-apps@2/app-with-deps";\n'
                "</script>",
                id="line-comment",
            ),
            pytest.param('<script>/* var M={initialize:"ui/initialize"}; */</script>', id="block-comment"),
            pytest.param(
                "<script>console.log(\"import { App } from '@modelcontextprotocol/ext-apps'\");</script>",
                id="import-inside-a-string",
            ),
            pytest.param("<style>/* <script>'ui/initialize'</script> */</style>", id="inside-style"),
            pytest.param("<title><script>'ui/initialize'</script></title>", id="inside-title"),
            pytest.param("<textarea><script>'ui/initialize'</script></textarea>", id="inside-textarea"),
            pytest.param("<div title=\"<script>'ui/initialize'</script>\"></div>", id="inside-an-attribute"),
            pytest.param('<script language="vbscript">method = "ui/initialize"</script>', id="other-language"),
            pytest.param(
                '<script nomodule src="https://unpkg.com/@modelcontextprotocol/ext-apps@2/app-with-deps"></script>',
                id="nomodule-script",
            ),
        ],
    )
    async def test_a_document_only_mentioning_it_still_gets_ag2ui(self, body: str) -> None:
        server = MCPServer(make_agent(), apps=[_card_app(body)])

        served = await _served_card(server)

        assert served.endswith(body)
        assert "window.ag2ui" in served

    @pytest.mark.parametrize(
        "body",
        [
            pytest.param(
                '<script type="module">\n'
                '// import { App } from "https://unpkg.com/@modelcontextprotocol/ext-apps@2/app-with-deps";\n'
                "ag2ui.onToolResult(console.log);\n"
                "</script>",
                id="commented-out-import",
            ),
            pytest.param(
                "<template><template></template><script>var M={initialize:'ui/initialize'};</script></template>"
                "<script>ag2ui.onToolResult(console.log);</script>",
                id="script-between-nested-templates",
            ),
        ],
    )
    async def test_a_document_calling_ag2ui_gets_it_without_a_warning(
        self, body: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        server = MCPServer(make_agent(), apps=[_card_app(body)])

        with caplog.at_level(logging.WARNING, logger="ag2.mcp.apps"):
            served = await _served_card(server)

        assert "window.ag2ui" in served
        assert caplog.text == ""

    @pytest.mark.parametrize(
        "use",
        [
            pytest.param("await ag2ui.ready;", id="bare"),
            pytest.param("await window.ag2ui.ready;", id="through-window"),
            pytest.param("await globalThis.ag2ui.ready;", id="through-globalThis"),
            pytest.param('await window["ag2ui"].ready;', id="through-a-bracket"),
            pytest.param("ag2ui?.onToolResult(console.log);", id="optional-chaining"),
            pytest.param("const { ready } = ag2ui;", id="destructured"),
        ],
    )
    async def test_a_document_mixing_both_gets_ag2ui_and_a_warning(
        self, use: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        body = UPSTREAM_CARD.replace("await app.connect();", f"await app.connect(); {use}")
        server = MCPServer(make_agent(), apps=[_card_app(body)])

        with caplog.at_level(logging.WARNING, logger="ag2.mcp.apps"):
            served = await _served_card(server)

        assert "window.ag2ui" in served
        assert "ui://shop/card" in caplog.text
        assert "two handshakes" in caplog.text

    async def test_an_event_handler_calling_ag2ui_gets_it_and_a_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        body = UPSTREAM_CARD.replace(
            '<div id="card"></div>',
            '<div id="card"></div><button onclick="ag2ui.callTool(\'add_to_cart\')">Add</button>',
        )
        server = MCPServer(make_agent(), apps=[_card_app(body)])

        with caplog.at_level(logging.WARNING, logger="ag2.mcp.apps"):
            served = await _served_card(server)

        assert "window.ag2ui" in served
        assert "two handshakes" in caplog.text

    async def test_a_body_from_a_provider_is_checked_on_every_read(self) -> None:
        bodies = iter([CARD, UPSTREAM_CARD])

        def body() -> str:
            return next(bodies)

        server = MCPServer(make_agent(), apps=[_card_app(body)])

        async with connect(server) as session:
            first = _body((await session.read_resource("ui://shop/card")).contents[0])
            second = _body((await session.read_resource("ui://shop/card")).contents[0])

        assert "window.ag2ui" in first
        assert second == UPSTREAM_CARD


@pytest.mark.asyncio
class TestDegradation:
    async def test_a_client_without_the_extension_does_not_see_the_binding(self) -> None:
        server = MCPServer(make_agent(), apps=[_card_app()])

        async with connect(server) as session:
            listed = await session.list_tools()
            called = await session.call_tool("show_item", {"item_id": "mug"})

        assert tool_named(listed, "show_item").meta is None
        # Still listed, still callable, and the text is the whole answer for it.
        assert text_of(called) == "mug costs 10."

    async def test_the_extension_without_the_mime_type_is_not_support(self) -> None:
        # Advertising the identifier alone says nothing about being able to render
        # ``text/html;profile=mcp-app``, which is the only thing the binding promises.
        server = MCPServer(make_agent(), apps=[_card_app()])

        async with connect(server, extensions={EXTENSION_ID: {}}) as session:
            listed = await session.list_tools()

        assert tool_named(listed, "show_item").meta is None

    async def test_other_meta_survives_the_withholding(self) -> None:
        app = MCPApp("ui://shop/card", CARD)

        @app.tool(meta={"com.example/hint": "left"})
        async def render() -> Item:
            """Render the card."""
            return Item("a", 1)

        async with connect(MCPServer(make_agent(), apps=[app])) as session:
            listed = await session.list_tools()

        assert tool_named(listed, "render").meta == {"com.example/hint": "left"}

    async def test_a_handler_can_ask_whether_the_client_will_render(self) -> None:
        app = MCPApp("ui://shop/card", CARD)

        @app.tool
        async def render(ctx: MCPRequestContext) -> str:
            """Word the answer differently when there will be no card."""
            return "a card is coming" if client_supports_apps(ctx) else "Espresso cup, $12, in stock."

        async with connect(MCPServer(make_agent(), apps=[app]), extensions=_UI_AD) as session:
            with_ui = await session.call_tool("render", {})
        async with connect(MCPServer(make_agent(), apps=[app])) as session:
            without_ui = await session.call_tool("render", {})

        assert text_of(with_ui) == "a card is coming"
        assert text_of(without_ui) == "Espresso cup, $12, in stock."

    async def test_document_provider_receives_request_scoped_dependencies(self) -> None:
        async def provider(access: object) -> AskContext:
            return AskContext(variables={"tenant": "north"}, dependencies={"catalog": {"sku": "mug"}})

        async def body(
            tenant: Annotated[str, Variable("tenant")],
            catalog: Annotated[dict[str, str], Inject("catalog")],
            ctx: MCPRequestContext,
        ) -> str:
            return f"<p>{tenant}:{catalog['sku']}:{ctx.session is not None}</p>"

        app = MCPApp("ui://shop/card", body, inject_runtime=False)

        async with connect(MCPServer(make_agent(), apps=[app], context_provider=provider)) as session:
            read = await session.read_resource("ui://shop/card")

        assert _body(read.contents[0]) == "<p>north:mug:True</p>"

    async def test_document_provider_keeps_a_defaulted_parameter(self) -> None:
        async def body(limit: int = 5) -> str:
            return f"<p>{limit}</p>"

        app = MCPApp("ui://shop/card", body, inject_runtime=False)

        async with connect(MCPServer(make_agent(), apps=[app])) as session:
            read = await session.read_resource("ui://shop/card")

        assert _body(read.contents[0]) == "<p>5</p>"

    async def test_a_modern_client_that_advertised_sees_the_binding(self) -> None:
        server = MCPServer(make_agent(), apps=[_card_app()])

        async with connect_modern(server, extensions=[advertise(EXTENSION_ID, {"mimeTypes": [APP_MIME_TYPE]})]) as s:
            listed = await s.list_tools()

        assert tool_named(listed, "show_item").meta == {"ui": {"resourceUri": "ui://shop/card"}}

    async def test_a_modern_client_that_advertised_nothing_does_not_see_it(self) -> None:
        server = MCPServer(make_agent(), apps=[_card_app()])

        async with connect_modern(server) as session:
            listed = await session.list_tools()
            called = await session.call_tool("show_item", {"item_id": "mug"})

        assert tool_named(listed, "show_item").meta is None
        assert text_of(called) == "mug costs 10."

    async def test_a_server_holding_an_app_advertises_the_extension(self) -> None:
        server = MCPServer(make_agent(), apps=[_card_app()])

        async with connect_modern(server) as session:
            discovered = DiscoverResult.model_validate(await session.send_discover(LATEST_MODERN_VERSION))

        assert discovered.capabilities.extensions == {EXTENSION_ID: {}}

    async def test_an_explicit_setting_wins_over_the_automatic_one(self) -> None:
        server = MCPServer(make_agent(), apps=[_card_app()], extensions={EXTENSION_ID: {"mimeTypes": ["x"]}})

        async with connect_modern(server) as session:
            discovered = DiscoverResult.model_validate(await session.send_discover(LATEST_MODERN_VERSION))

        assert discovered.capabilities.extensions == {EXTENSION_ID: {"mimeTypes": ["x"]}}

    async def test_a_server_without_apps_advertises_nothing(self) -> None:
        @mcp_tool
        async def plain() -> str:
            """A tool with no document."""
            return "ok"

        async with connect_modern(MCPServer(make_agent(), tools=[plain])) as session:
            discovered = DiscoverResult.model_validate(await session.send_discover(LATEST_MODERN_VERSION))

        assert discovered.capabilities.extensions is None

    async def test_withholding_the_binding_is_logged_once_per_connection(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        server = MCPServer(make_agent(), apps=[_card_app()])

        with caplog.at_level(logging.WARNING, logger="ag2.mcp.server"):
            async with connect(server) as first:
                await first.list_tools()
                await first.list_tools()
            async with connect(server) as second:
                await second.list_tools()

        withheld = [r.getMessage() for r in caplog.records if r.name == "ag2.mcp.server"]
        assert len(withheld) == 2
        assert all("'show_item'" in message and EXTENSION_ID in message for message in withheld)

    async def test_a_client_that_advertised_is_not_warned(self, caplog: pytest.LogCaptureFixture) -> None:
        server = MCPServer(make_agent(), apps=[_card_app()])

        with caplog.at_level(logging.WARNING, logger="ag2.mcp.server"):
            async with connect(server, extensions=_UI_AD) as session:
                await session.list_tools()

        assert [r for r in caplog.records if r.name == "ag2.mcp.server"] == []


@pytest.mark.asyncio
class TestWhichToolAnswered:
    async def test_a_result_names_the_tool_that_produced_it(self) -> None:
        server = MCPServer(make_agent(), apps=[_card_app()])

        async with connect(server, extensions=_UI_AD) as session:
            result = await session.call_tool("show_item", {"item_id": "mug"})

        assert result.meta == {TOOL_META_KEY: "show_item"}
        assert result.structured_content == {"name": "mug", "price": 10}

    async def test_a_renamed_tool_is_stamped_with_its_advertised_name(self) -> None:
        app = MCPApp("ui://shop/card", CARD)

        @app.tool(name="show")
        async def show_item() -> Item:
            """Show a product card."""
            return Item("mug", 10)

        async with connect(MCPServer(make_agent(), apps=[app]), extensions=_UI_AD) as session:
            result = await session.call_tool("show", {})

        assert result.meta == {TOOL_META_KEY: "show"}

    async def test_a_fully_formed_result_is_stamped_too(self) -> None:
        app = MCPApp("ui://shop/card", CARD)

        @app.tool
        async def render() -> CallToolResult:
            """Render, stating text and data separately."""
            return CallToolResult(
                content=[TextContent(type="text", text="a mug")],
                structuredContent={"name": "mug"},
            )

        async with connect(MCPServer(make_agent(), apps=[app]), extensions=_UI_AD) as session:
            result = await session.call_tool("render", {})

        assert result.meta == {TOOL_META_KEY: "render"}
        assert text_of(result) == "a mug"
        assert result.structured_content == {"name": "mug"}

    async def test_an_author_who_sets_the_key_keeps_their_value(self) -> None:
        app = MCPApp("ui://shop/card", CARD)

        @app.tool
        async def render() -> CallToolResult:
            """Route by my own scheme rather than by tool name."""
            return CallToolResult(content=[], _meta={TOOL_META_KEY: "card:refresh"})

        async with connect(MCPServer(make_agent(), apps=[app]), extensions=_UI_AD) as session:
            result = await session.call_tool("render", {})

        assert result.meta == {TOOL_META_KEY: "card:refresh"}

    async def test_other_meta_the_author_set_is_preserved_alongside_the_stamp(self) -> None:
        app = MCPApp("ui://shop/card", CARD)

        @app.tool
        async def render() -> CallToolResult:
            """Render with metadata of my own."""
            return CallToolResult(content=[], _meta={"com.example/rev": 3})

        async with connect(MCPServer(make_agent(), apps=[app]), extensions=_UI_AD) as session:
            result = await session.call_tool("render", {})

        assert result.meta == {"com.example/rev": 3, TOOL_META_KEY: "render"}

    async def test_a_tool_outside_an_app_carries_no_stamp(self) -> None:
        @mcp_tool
        async def plain() -> Item:
            """A tool with no document."""
            return Item("mug", 10)

        async with connect(MCPServer(make_agent(), tools=[plain])) as session:
            result = await session.call_tool("plain", {})

        assert result.meta is None

    async def test_the_stamp_survives_the_binding_being_withheld(self) -> None:
        # The stamp is on the *result* and the binding is on the *tool*; a client
        # without UI support loses one and not the other.
        server = MCPServer(make_agent(), apps=[_card_app()])

        async with connect(server) as session:
            result = await session.call_tool("show_item", {"item_id": "mug"})

        assert result.meta == {TOOL_META_KEY: "show_item"}


@pytest.mark.asyncio
class TestDecomposition:
    async def test_registering_the_pieces_by_hand_is_the_same_server(self) -> None:
        """``apps=[app]`` is shorthand, and this holds it to that.

        Compares what a client actually receives — the advertised tool, the
        resource listing, the document read — between the two registrations.
        """
        shorthand = MCPServer(make_agent(), apps=[_card_app(listed=True)])
        by_hand_app = _card_app(listed=True)
        by_hand = MCPServer(make_agent(), tools=by_hand_app.tools, resources=[by_hand_app.resource])

        async with connect(shorthand, extensions=_UI_AD) as session:
            a_tools = await session.list_tools()
            a_resources = await session.list_resources()
            a_read = await session.read_resource("ui://shop/card")
            a_call = await session.call_tool("show_item", {"item_id": "mug"})
        async with connect(by_hand, extensions=_UI_AD) as session:
            b_tools = await session.list_tools()
            b_resources = await session.list_resources()
            b_read = await session.read_resource("ui://shop/card")
            b_call = await session.call_tool("show_item", {"item_id": "mug"})

        assert a_tools.model_dump() == b_tools.model_dump()
        assert a_resources.model_dump() == b_resources.model_dump()
        assert a_read.model_dump() == b_read.model_dump()
        assert a_call.model_dump() == b_call.model_dump()

    async def test_registering_the_pieces_by_hand_resolves_context_the_same_way(self) -> None:
        """The decomposition holds for request-scoped values, not just static ones.

        Registration must not be what decides whether a ``Variable``, an
        injected dependency or the live request context reaches a document and
        its tools.
        """

        async def provider(access: object) -> AskContext:
            return AskContext(variables={"tenant": "north"}, dependencies={"catalog": {"sku": "mug"}})

        def build(app: MCPApp) -> MCPApp:
            @app.tool
            async def whoami(
                tenant: Annotated[str, Variable("tenant")],
                catalog: Annotated[dict[str, str], Inject("catalog")],
                ctx: MCPRequestContext,
            ) -> str:
                """Report the request-scoped values."""
                return f"{tenant}:{catalog['sku']}:{ctx.session is not None}"

            return app

        def app_for() -> MCPApp:
            async def body(tenant: Annotated[str, Variable("tenant")]) -> str:
                return f"<p>{tenant}</p>"

            return build(MCPApp("ui://shop/card", body, inject_runtime=False, title=Variable("tenant"), listed=True))

        shorthand = MCPServer(make_agent(), apps=[app_for()], context_provider=provider)
        by_hand_app = app_for()
        by_hand = MCPServer(
            make_agent(),
            tools=by_hand_app.tools,
            resources=[by_hand_app.resource],
            context_provider=provider,
        )

        async with connect(shorthand, extensions=_UI_AD) as session:
            a_resources = await session.list_resources()
            a_read = await session.read_resource("ui://shop/card")
            a_call = await session.call_tool("whoami", {})
        async with connect(by_hand, extensions=_UI_AD) as session:
            b_resources = await session.list_resources()
            b_read = await session.read_resource("ui://shop/card")
            b_call = await session.call_tool("whoami", {})

        assert _body(a_read.contents[0]) == "<p>north</p>"
        assert text_of(a_call) == "north:mug:True"
        assert a_resources.model_dump() == b_resources.model_dump()
        assert a_read.model_dump() == b_read.model_dump()
        assert a_call.model_dump() == b_call.model_dump()

    async def test_the_extension_advertisement_follows_the_tools_too(self) -> None:
        app = _card_app()
        by_hand = MCPServer(make_agent(), tools=app.tools, resources=[app.resource])

        async with connect_modern(by_hand) as session:
            discovered = DiscoverResult.model_validate(await session.send_discover(LATEST_MODERN_VERSION))

        assert discovered.capabilities.extensions == {EXTENSION_ID: {}}

    async def test_an_apps_tool_names_still_conflict_with_the_agents(self) -> None:
        app = MCPApp("ui://shop/card", CARD)

        @app.tool(name="ask")
        async def render() -> Item:
            """Collide with the conversational tool."""
            return Item("a", 1)

        with pytest.raises(MCPToolNameConflictError, match="conversational tool"):
            MCPServer(make_agent(), apps=[app])

    async def test_an_existing_tool_is_copied_when_bound_to_an_app(self) -> None:
        @mcp_tool(meta={"com.example/hint": "left"})
        async def render() -> str:
            """Render."""
            return "ok"

        app = MCPApp("ui://shop/card", CARD, tools=[render])

        assert render.meta == {"com.example/hint": "left"}
        assert app.tools[0].meta == {"com.example/hint": "left", "ui": {"resourceUri": "ui://shop/card"}}

    async def test_late_tool_registration_after_server_construction_is_rejected(self) -> None:
        app = _card_app()
        MCPServer(make_agent(), apps=[app])

        with pytest.raises(MCPAppFrozenError) as caught:

            @app.tool
            async def late() -> str:
                """Too late."""
                return "late"

        # A dedicated error, not a bare ValueError, and it names the tool that
        # would have gone missing rather than only the app.
        assert isinstance(caught.value, MCPServerError)
        assert "late" in str(caught.value)
        assert "ui://shop/card" in str(caught.value)

    async def test_a_frozen_app_can_be_registered_more_than_once(self) -> None:
        app = _card_app()

        MCPServer(make_agent(), apps=[app])
        MCPServer(make_agent(), apps=[app])


@pytest.mark.asyncio
async def test_an_ordinary_tool_alongside_an_app_keeps_its_shape() -> None:
    @mcp_tool
    async def plain(word: str) -> str:
        """Echo a word."""
        return word

    server = MCPServer(make_agent(), tools=[plain], apps=[_card_app()])

    async with connect(server, extensions=_UI_AD) as session:
        listed = await session.list_tools()
        result = await session.call_tool("plain", {"word": "hi"})

    advertised = tool_named(listed, "plain")

    assert advertised.meta is None
    assert advertised.output_schema is None
    assert text_of(result) == "hi"
    assert result.meta is None


@pytest.mark.asyncio
class TestAnAppToolOutsideTheServer:
    """An app tool is still the function it wraps, and is not an agent tool."""

    async def test_it_is_callable_like_the_function_it_wraps(self) -> None:
        app = MCPApp("ui://counter", CARD)

        @app.tool
        async def increment(count: int, by: int = 1) -> dict[str, int]:
            """Add to the counter."""
            return {"count": count + by}

        assert await increment(1, by=2) == {"count": 3}

    async def test_a_sync_mcp_tool_is_callable_like_its_function(self) -> None:
        @mcp_tool
        def double(x: int) -> int:
            """Double x."""
            return x * 2

        assert double(4) == 8

    async def test_a_tool_built_from_a_handler_explains_how_to_call_it(self) -> None:
        async def echo(arguments: dict[str, Any], ctx: Any) -> str:
            return str(arguments)

        built = MCPFunctionTool("echo", "Echo.", echo)

        with pytest.raises(TypeError, match=r"\.call\("):
            built()

    async def test_giving_it_to_an_agent_names_the_fix(self) -> None:
        [show_item] = _card_app().tools

        with pytest.raises(TypeError, match=r"MCPServer\(tools=\.\.\.\).*@tool"):
            Agent("shop", tools=[show_item])
