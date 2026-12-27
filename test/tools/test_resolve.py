# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context, Variable
from ag2.tools import (
    ContainerAutoEnvironment,
    FileSearchTool,
    GoogleMapsTool,
    ImageGenerationTool,
    MCPServerTool,
    ShellTool,
    UserLocation,
    WebFetchTool,
    WebSearchTool,
    XSearchTool,
)
from ag2.tools.builtin.retrieval import RetrievalTool
from ag2.tools.builtin.web_fetch import UrlSources


@pytest.mark.asyncio
class TestWebSearchToolVariable:
    async def test_resolved(self, context: Context) -> None:
        location = UserLocation(city="Berlin", country="DE")
        context.variables["loc"] = location
        tool = WebSearchTool(
            user_location=Variable("loc", default=UserLocation(country="US")),
            max_uses=Variable("limit", default=3),
            allowed_domains=Variable("domains", default_factory=list),
            search_context_size="high",
        )

        [schema] = await tool.schemas(context)

        assert schema.user_location is location
        assert schema.max_uses == 3
        assert schema.allowed_domains == []
        assert schema.search_context_size == "high"
        assert schema.blocked_domains is None

    async def test_missing_raises(self, context: Context) -> None:
        with pytest.raises(KeyError, match="loc"):
            await WebSearchTool(user_location=Variable("loc")).schemas(context)


@pytest.mark.asyncio
class TestWebFetchToolVariable:
    async def test_resolved(self, context: Context) -> None:
        sources = UrlSources(user_input="none")
        context.variables.update(limit=10, fetch_policy=sources)
        tool = WebFetchTool(max_uses=Variable("limit"), url_sources=Variable("fetch_policy"))

        [schema] = await tool.schemas(context)

        assert schema.max_uses == 10
        assert schema.url_sources is sources

    @pytest.mark.parametrize("missing", ["limit", "fetch_policy"])
    async def test_missing_raises(self, context: Context, missing: str) -> None:
        tool = (
            WebFetchTool(max_uses=Variable("limit"))
            if missing == "limit"
            else WebFetchTool(url_sources=Variable("fetch_policy"))
        )
        with pytest.raises(KeyError, match=missing):
            await tool.schemas(context)


@pytest.mark.asyncio
class TestShellToolVariable:
    async def test_resolved(self, context: Context) -> None:
        env = ContainerAutoEnvironment()
        context.variables["env"] = env
        [schema] = await ShellTool(environment=Variable("env")).schemas(context)
        assert schema.environment is env

    async def test_missing_raises(self, context: Context) -> None:
        with pytest.raises(KeyError, match="env"):
            await ShellTool(environment=Variable("env")).schemas(context)


@pytest.mark.asyncio
class TestImageGenerationToolVariable:
    async def test_resolved(self, context: Context) -> None:
        context.variables["image_size"] = "1536x1024"
        tool = ImageGenerationTool(quality="high", size=Variable("image_size"))
        [schema] = await tool.schemas(context)
        assert schema.quality == "high"
        assert schema.size == "1536x1024"

    async def test_missing_raises(self, context: Context) -> None:
        with pytest.raises(KeyError, match="partial_images"):
            await ImageGenerationTool(partial_images=Variable("partial_images")).schemas(context)


@pytest.mark.asyncio
class TestMCPServerToolVariable:
    async def test_resolved(self, context: Context) -> None:
        context.variables["url"] = "https://mcp.example.com/sse"
        tool = MCPServerTool(server_url=Variable("url"), server_label="test-mcp")
        [schema] = await tool.schemas(context)
        assert schema.server_url == "https://mcp.example.com/sse"
        assert schema.server_label == "test-mcp"

    async def test_missing_raises(self, context: Context) -> None:
        with pytest.raises(KeyError, match="url"):
            await MCPServerTool(server_url=Variable("url"), server_label="test-mcp").schemas(context)


@pytest.mark.asyncio
class TestXSearchToolVariable:
    async def test_resolved(self, context: Context) -> None:
        context.variables["handles"] = ["xai"]
        [schema] = await XSearchTool(allowed_x_handles=Variable("handles")).schemas(context)
        assert schema.allowed_x_handles == ["xai"]

    async def test_missing_raises(self, context: Context) -> None:
        with pytest.raises(KeyError, match="handles"):
            await XSearchTool(allowed_x_handles=Variable("handles")).schemas(context)


@pytest.mark.asyncio
class TestRetrievalToolVariable:
    async def test_resolved(self, context: Context) -> None:
        context.variables["kid"] = "kb_from_ctx"
        [schema] = await RetrievalTool(Variable("kid")).schemas(context)
        assert schema.knowledge_id == "kb_from_ctx"

    async def test_missing_raises(self, context: Context) -> None:
        with pytest.raises(KeyError, match="kid"):
            await RetrievalTool(Variable("kid")).schemas(context)


@pytest.mark.asyncio
class TestFileSearchToolVariable:
    async def test_resolved(self, context: Context) -> None:
        context.variables.update(stores=["projects/p/fileSearchStores/s"], ids=["vs_1"])
        tool = FileSearchTool(
            store_names=Variable("stores"), vector_store_ids=Variable("ids"), metadata_filter='author="A"'
        )
        [schema] = await tool.schemas(context)
        assert schema.store_names == ["projects/p/fileSearchStores/s"]
        assert schema.vector_store_ids == ["vs_1"]
        assert schema.metadata_filter == 'author="A"'

    @pytest.mark.parametrize("missing", ["stores", "ids"])
    async def test_missing_raises(self, context: Context, missing: str) -> None:
        tool = (
            FileSearchTool(store_names=Variable("stores"))
            if missing == "stores"
            else FileSearchTool(vector_store_ids=Variable("ids"))
        )
        with pytest.raises(KeyError, match=missing):
            await tool.schemas(context)


@pytest.mark.asyncio
class TestGoogleMapsToolVariable:
    async def test_resolved(self, context: Context) -> None:
        context.variables["lat"] = 37.4
        [schema] = await GoogleMapsTool(latitude=Variable("lat"), longitude=-122.1).schemas(context)
        assert schema.latitude == 37.4
        assert schema.longitude == -122.1

    async def test_missing_raises(self, context: Context) -> None:
        with pytest.raises(KeyError, match="lat"):
            await GoogleMapsTool(latitude=Variable("lat")).schemas(context)
