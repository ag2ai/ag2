# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Literal

import pytest
from dirty_equals import IsPartialDict

from ag2 import Context
from ag2.config.anthropic import AnthropicConfig
from ag2.config.anthropic.mappers import tool_to_api
from ag2.exceptions import WebFetchOptionUnsupportedError, WebFetchUrlSourceToolNotFoundError
from ag2.tools import MCPServerTool, WebFetchTool, WebSearchTool
from ag2.tools.builtin.web_fetch import WEB_FETCH_VERSIONS, ExceptTools, OnlyTools, UrlSources, WebFetchVersions
from test.config.anthropic._helpers import MessagesAPI, send


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool,expected",
    [
        *[
            pytest.param(
                WebFetchTool(strict=True, version=version),
                {"type": version, "name": "web_fetch", "strict": True},
                id=f"strict-{version}",
            )
            for version in WEB_FETCH_VERSIONS
        ],
        *[
            pytest.param(
                WebFetchTool(use_cache=False, version=version),
                {"type": version, "name": "web_fetch", "use_cache": False},
                id=f"no-cache-{version}",
            )
            for version in WEB_FETCH_VERSIONS
            if version >= "web_fetch_20260309"
        ],
        pytest.param(
            WebFetchTool(response_inclusion="excluded", version="web_fetch_20260318"),
            {"type": "web_fetch_20260318", "name": "web_fetch", "response_inclusion": "excluded"},
            id="exclude-response",
        ),
        pytest.param(
            WebFetchTool(strict=True, use_cache=False, response_inclusion="excluded", version="web_fetch_20260318"),
            {
                "type": "web_fetch_20260318",
                "name": "web_fetch",
                "strict": True,
                "use_cache": False,
                "response_inclusion": "excluded",
            },
            id="combined-options",
        ),
        pytest.param(
            WebFetchTool(max_uses=3, citations=True, version="web_fetch_20260318"),
            {"type": "web_fetch_20260318", "name": "web_fetch", "max_uses": 3, "citations": {"enabled": True}},
            id="citations",
        ),
        pytest.param(
            WebFetchTool(url_sources=UrlSources(user_input="none")),
            {"type": "web_fetch_20250910", "name": "web_fetch", "url_sources": {"user_input": {"type": "none"}}},
            id="exclude-user-input",
        ),
    ],
)
class TestWebFetchOptions:
    async def test_mapper(self, context: Context, tool: WebFetchTool, expected: dict[str, object]) -> None:
        [schema] = await tool.schemas(context)
        assert tool_to_api(schema) == expected

    async def test_options_survive_serialization(
        self,
        context: Context,
        config: AnthropicConfig,
        api: MessagesAPI,
        tool: WebFetchTool,
        expected: dict[str, object],
    ) -> None:
        await send(config.create(), context, tools=await tool.schemas(context))
        assert api.body == IsPartialDict({"tools": [expected]})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool,error",
    [
        *[
            pytest.param(
                WebFetchTool(use_cache=True, version=version),
                f"use_cache.*{version}.*web_fetch_20260309",
                id=f"use-cache-{version}",
            )
            for version in WEB_FETCH_VERSIONS
            if version < "web_fetch_20260309"
        ],
        *[
            pytest.param(
                WebFetchTool(response_inclusion="full", version=version),
                f"response_inclusion.*{version}.*web_fetch_20260318",
                id=f"response-inclusion-{version}",
            )
            for version in WEB_FETCH_VERSIONS
            if version < "web_fetch_20260318"
        ],
    ],
)
class TestWebFetchVersionErrors:
    async def test_mapper_names_option_and_required_version(
        self, context: Context, tool: WebFetchTool, error: str
    ) -> None:
        [schema] = await tool.schemas(context)
        with pytest.raises(WebFetchOptionUnsupportedError, match=error):
            tool_to_api(schema)

    async def test_incompatible_version_is_refused_before_sending(
        self, context: Context, config: AnthropicConfig, api: MessagesAPI, tool: WebFetchTool, error: str
    ) -> None:
        schemas = await tool.schemas(context)
        with pytest.raises(WebFetchOptionUnsupportedError, match=error):
            await send(config.create(), context, tools=schemas)
        assert not api.requests


@pytest.mark.asyncio
class TestWebFetchMapping:
    @pytest.mark.parametrize(
        "tool,version",
        [
            (WebFetchTool(), "web_fetch_20250910"),
            (WebFetchTool(version="web_fetch_20260209"), "web_fetch_20260209"),
            (WebFetchTool(url_sources=UrlSources()), "web_fetch_20250910"),
        ],
        ids=["default", "dynamic-version", "empty-sources"],
    )
    async def test_unset_options_are_omitted(
        self, context: Context, tool: WebFetchTool, version: WebFetchVersions
    ) -> None:
        [schema] = await tool.schemas(context)
        assert tool_to_api(schema) == {"type": version, "name": "web_fetch"}

    @pytest.mark.parametrize(
        "version,strict,use_cache,inclusion,expected",
        [
            (None, None, None, None, {"type": "web_fetch_20250910"}),
            (
                "web_fetch_20260318",
                True,
                False,
                "excluded",
                {"type": "web_fetch_20260318", "strict": True, "use_cache": False, "response_inclusion": "excluded"},
            ),
        ],
        ids=["default", "with-versioned-options"],
    )
    async def test_limits_domains_and_citations(
        self,
        context: Context,
        version: WebFetchVersions | None,
        strict: bool | None,
        use_cache: bool | None,
        inclusion: Literal["excluded"] | None,
        expected: dict[str, object],
    ) -> None:
        tool = WebFetchTool(
            max_uses=5,
            allowed_domains=["docs.example.com"],
            blocked_domains=["private.example.com"],
            citations=True,
            max_content_tokens=50000,
            strict=strict,
            use_cache=use_cache,
            response_inclusion=inclusion,
            version=version,
        )
        [schema] = await tool.schemas(context)
        assert tool_to_api(schema) == {
            "name": "web_fetch",
            "max_uses": 5,
            "allowed_domains": ["docs.example.com"],
            "blocked_domains": ["private.example.com"],
            "citations": {"enabled": True},
            "max_content_tokens": 50000,
            **expected,
        }

    @pytest.mark.parametrize("version", WEB_FETCH_VERSIONS)
    async def test_url_sources_is_carried_by_every_version(self, context: Context, version: WebFetchVersions) -> None:
        tool = WebFetchTool(url_sources=UrlSources(client_tool_results="none"), version=version)
        [schema] = await tool.schemas(context)
        assert tool_to_api(schema) == {
            "name": "web_fetch",
            "type": version,
            "url_sources": {"client_tool_results": {"type": "none"}},
        }

    async def test_url_sources_names_the_tools_a_filter_lists(self, context: Context) -> None:
        tool = WebFetchTool(
            url_sources=UrlSources(
                user_input="all",
                client_tool_results=OnlyTools(["search_docs"]),
                server_tool_results=ExceptTools(["web_search"]),
            )
        )
        [schema] = await tool.schemas(context)
        assert tool_to_api(schema) == {
            "type": "web_fetch_20250910",
            "name": "web_fetch",
            "url_sources": {
                "user_input": {"type": "all"},
                "client_tool_results": {
                    "type": "only",
                    "tools": [{"type": "tool_reference", "name": "search_docs"}],
                },
                "server_tool_results": {
                    "type": "except",
                    "tools": [{"type": "tool_reference", "name": "web_search"}],
                },
            },
        }


@pytest.mark.asyncio
class TestWebFetchRequests:
    @pytest.mark.parametrize(
        "sources,name,mcp",
        [
            (UrlSources(client_tool_results=OnlyTools(["search_docs"])), "search_docs", None),
            (UrlSources(server_tool_results=ExceptTools(["web_search"])), "web_search", None),
            (
                UrlSources(client_tool_results=OnlyTools(["read_page"])),
                "read_page",
                MCPServerTool(server_url="https://mcp.example.com/x", server_label="x", blocked_tools=["read_page"]),
            ),
        ],
        ids=["missing-client-tool", "missing-server-tool", "blocked-mcp-tool"],
    )
    async def test_filter_must_name_a_declared_enabled_tool(
        self,
        context: Context,
        config: AnthropicConfig,
        api: MessagesAPI,
        sources: UrlSources,
        name: str,
        mcp: MCPServerTool | None,
    ) -> None:
        fetch = await WebFetchTool(url_sources=sources).schemas(context)
        additional = await mcp.schemas(context) if mcp else []
        with pytest.raises(WebFetchUrlSourceToolNotFoundError, match=name):
            await send(config.create(), context, tools=[*fetch, *additional])
        assert not api.requests

    @pytest.mark.parametrize(
        "sources,tool,source,name,expected",
        [
            (
                UrlSources(client_tool_results=OnlyTools(["read_page"])),
                MCPServerTool(server_url="https://mcp.example.com/x", server_label="x", allowed_tools=["read_page"]),
                "client_tool_results",
                "read_page",
                {
                    "type": "mcp_toolset",
                    "mcp_server_name": "x",
                    "configs": {"read_page": {"enabled": True}},
                    "default_config": {"enabled": False},
                },
            ),
            (
                UrlSources(server_tool_results=OnlyTools(["web_search"])),
                WebSearchTool(),
                "server_tool_results",
                "web_search",
                {"type": "web_search_20250305", "name": "web_search"},
            ),
        ],
        ids=["enabled-mcp-tool", "web-search"],
    )
    async def test_filter_can_name_a_declared_tool(
        self,
        context: Context,
        config: AnthropicConfig,
        api: MessagesAPI,
        sources: UrlSources,
        tool: MCPServerTool | WebSearchTool,
        source: str,
        name: str,
        expected: dict[str, object],
    ) -> None:
        fetch = await WebFetchTool(url_sources=sources).schemas(context)
        await send(config.create(), context, tools=[*fetch, *await tool.schemas(context)])
        assert api.body == IsPartialDict({
            "tools": [
                {
                    "type": "web_fetch_20250910",
                    "name": "web_fetch",
                    "url_sources": {source: {"type": "only", "tools": [{"type": "tool_reference", "name": name}]}},
                },
                expected,
            ]
        })

    async def test_every_option_with_mcp_and_search(
        self, context: Context, config: AnthropicConfig, api: MessagesAPI
    ) -> None:
        fetch = await WebFetchTool(
            max_uses=3,
            allowed_domains=["example.com"],
            blocked_domains=["evil.example"],
            citations=True,
            max_content_tokens=1024,
            strict=True,
            use_cache=False,
            response_inclusion="excluded",
            url_sources=UrlSources(
                user_input="none",
                client_tool_results=ExceptTools(["read_page"]),
                server_tool_results=OnlyTools(["web_search"]),
            ),
            version="web_fetch_20260318",
        ).schemas(context)
        search = await WebSearchTool().schemas(context)
        mcp = await MCPServerTool(
            server_url="https://mcp.example.com/x", server_label="x", allowed_tools=["read_page"]
        ).schemas(context)
        await send(config.create(), context, tools=[*fetch, *search, *mcp])
        assert api.body == IsPartialDict({
            "tools": [
                {
                    "type": "web_fetch_20260318",
                    "name": "web_fetch",
                    "max_uses": 3,
                    "allowed_domains": ["example.com"],
                    "blocked_domains": ["evil.example"],
                    "citations": {"enabled": True},
                    "max_content_tokens": 1024,
                    "strict": True,
                    "use_cache": False,
                    "response_inclusion": "excluded",
                    "url_sources": {
                        "user_input": {"type": "none"},
                        "client_tool_results": {
                            "type": "except",
                            "tools": [{"type": "tool_reference", "name": "read_page"}],
                        },
                        "server_tool_results": {
                            "type": "only",
                            "tools": [{"type": "tool_reference", "name": "web_search"}],
                        },
                    },
                },
                {"type": "web_search_20250305", "name": "web_search"},
                {
                    "type": "mcp_toolset",
                    "mcp_server_name": "x",
                    "default_config": {"enabled": False},
                    "configs": {"read_page": {"enabled": True}},
                },
            ]
        })
