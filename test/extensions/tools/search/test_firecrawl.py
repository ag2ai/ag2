# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
from collections.abc import AsyncIterator, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

import httpx
import pytest
from dirty_equals import IsPartialDict

pytest.importorskip("firecrawl")
pytest.importorskip("respx")

import respx
from firecrawl.v2.utils.error_handler import FirecrawlError, PaymentRequiredError, UnauthorizedError
from respx import MockRouter

from ag2 import Context, MemoryStream, Variable
from ag2.extensions.tools.search import FirecrawlToolkit
from ag2.extensions.tools.search.firecrawl import (
    FirecrawlNewsResult,
    FirecrawlScrapeResult,
    FirecrawlSearchResponse,
    FirecrawlSearchResult,
)
from ag2.testing import Gate
from ag2.tools import ToolResult
from test.extensions._helpers import run_module

from ._helpers import functions, invoke


@pytest.fixture
def toolkit() -> FirecrawlToolkit:
    return FirecrawlToolkit(api_key="fc-test")


def _scrape_options(**overrides: object) -> IsPartialDict:
    # SDK-only fields (e.g. skipTlsVerification) vary between Firecrawl 4.x releases.
    return IsPartialDict({
        "formats": ["markdown"],
        "onlyMainContent": True,
        "blockAds": True,
        "storeInCache": True,
        "maxAge": 14_400_000,
        "mobile": False,
        **overrides,
    })


def _assert_post(
    router: MockRouter,
    endpoint: str,
    body: Mapping[str, object],
    *,
    api_url: str = "https://api.firecrawl.dev",
    key: str = "fc-test",
) -> None:
    assert router.calls.call_count == 1
    request = router.calls.last.request
    assert request.method == "POST"
    assert request.url == httpx.URL(f"{api_url}/v2/{endpoint}")
    assert dict(request.headers) == IsPartialDict({
        "authorization": f"Bearer {key}",
        "content-type": "application/json",
    })
    if endpoint == "search":
        assert json.loads(request.content) == {"origin": "ag2", "limit": 5, "timeout": 300_000, **body}
    else:
        assert json.loads(request.content) == _scrape_options(origin="ag2", **body)


@pytest.mark.asyncio
class TestSchema:
    async def test_default_tools(self, toolkit: FirecrawlToolkit, context: Context) -> None:
        search, scrape = await functions(toolkit, context)

        assert (search.name, scrape.name) == ("firecrawl_search", "firecrawl_scrape")
        assert search.parameters == {
            "type": "object",
            "required": ["query"],
            "properties": {"query": IsPartialDict({"type": "string", "description": "The search query string."})},
        }
        assert scrape.parameters == {
            "type": "object",
            "required": ["url"],
            "properties": {
                "url": IsPartialDict({"type": "string", "description": "The http or https URL of the page to read."})
            },
        }

    async def test_custom_search(self, toolkit: FirecrawlToolkit, context: Context, respx_mock: MockRouter) -> None:
        search = toolkit.search(name="web_search", description="Custom Firecrawl search.")
        [definition] = await functions(search, context)
        assert (definition.name, definition.description) == ("web_search", "Custom Firecrawl search.")
        respx_mock.post().respond(json={"success": True, "data": {}})

        result = await invoke(search, "web_search", {"query": "nothing"})

        _assert_post(respx_mock, "search", {"query": "nothing"})
        assert result == ToolResult(FirecrawlSearchResponse(query="nothing"))


@pytest.mark.parametrize("key", [None, "fc-from-env"])
def test_optional_api_key(key: str | None) -> None:
    run_module(__name__, env={"FIRECRAWL_API_KEY": key} if key else None)


async def _check_optional_api_key() -> None:
    # Run in a fresh interpreter, without reading or changing the parent's credentials.
    with respx.mock() as router:
        toolkit = FirecrawlToolkit()
        definitions = await functions(toolkit, Context(stream=MemoryStream()))
        assert [definition.name for definition in definitions] == ["firecrawl_search", "firecrawl_scrape"]
        assert not router.calls
        if "FIRECRAWL_API_KEY" in os.environ:
            assert os.environ["FIRECRAWL_API_KEY"] == "fc-from-env"
            router.post().respond(json={"success": True, "data": {"web": []}})
            result = await invoke(toolkit, "firecrawl_search", {"query": "AG2"})
            _assert_post(router, "search", {"query": "AG2"}, key="fc-from-env")
            assert result == ToolResult(FirecrawlSearchResponse(query="AG2"))


@pytest.mark.asyncio
class TestSearch:
    async def test_ranked_web_results(self, toolkit: FirecrawlToolkit, respx_mock: MockRouter) -> None:
        respx_mock.post().respond(
            json={
                "success": True,
                "data": {
                    "web": [
                        {"url": "https://ag2.ai", "title": "AG2", "description": "Agent framework", "position": 1},
                        {
                            "url": "https://github.com/ag2ai/ag2",
                            "title": "Source",
                            "description": "Repo",
                            "position": 4,
                        },
                    ]
                },
            }
        )

        result = await invoke(toolkit, "firecrawl_search", {"query": "AG2 framework"})

        _assert_post(respx_mock, "search", {"query": "AG2 framework"})
        assert result == ToolResult(
            FirecrawlSearchResponse(
                query="AG2 framework",
                web=[
                    FirecrawlSearchResult("https://ag2.ai", title="AG2", description="Agent framework", position=1),
                    FirecrawlSearchResult(
                        "https://github.com/ag2ai/ag2", title="Source", description="Repo", position=4
                    ),
                ],
            )
        )

    async def test_search_filters(self, toolkit: FirecrawlToolkit, respx_mock: MockRouter) -> None:
        search = toolkit.search(
            limit=3,
            sources=["web", "news"],
            categories=["pdf"],
            include_domains=["ag2.ai"],
            tbs="qdr:w",
            location="Germany",
            country="DE",
            ignore_invalid_urls=True,
            timeout=30_000,
        )
        respx_mock.post().respond(json={"success": True, "data": {"web": [], "news": []}})

        result = await invoke(search, "firecrawl_search", {"query": "AG2"})

        _assert_post(
            respx_mock,
            "search",
            {
                "query": "AG2",
                "limit": 3,
                "sources": [{"type": "web"}, {"type": "news"}],
                "categories": [{"type": "pdf"}],
                "includeDomains": ["ag2.ai"],
                "tbs": "qdr:w",
                "location": "Germany",
                "country": "DE",
                "ignoreInvalidURLs": True,
                "timeout": 30_000,
            },
        )
        assert result == ToolResult(FirecrawlSearchResponse(query="AG2"))

    async def test_news_without_scraping(self, toolkit: FirecrawlToolkit, respx_mock: MockRouter) -> None:
        search = toolkit.search(
            sources=Variable(), exclude_domains=["example.com"], scrape_results=False, scrape_max_age=0
        )
        respx_mock.post().respond(
            json={
                "success": True,
                "data": {
                    "news": [
                        {
                            "title": "AG2 released",
                            "url": "https://news.example/ag2",
                            "snippet": "A new release.",
                            "date": "2 days ago",
                            "position": 3,
                        },
                        {"title": "No URL"},
                    ]
                },
            }
        )

        result = await invoke(search, "firecrawl_search", {"query": "AG2"}, variables={"sources": "news"})

        _assert_post(
            respx_mock, "search", {"query": "AG2", "sources": [{"type": "news"}], "excludeDomains": ["example.com"]}
        )
        assert result == ToolResult(
            FirecrawlSearchResponse(
                query="AG2",
                news=[
                    FirecrawlNewsResult(
                        "https://news.example/ag2",
                        title="AG2 released",
                        snippet="A new release.",
                        date="2 days ago",
                        position=3,
                    ),
                    FirecrawlNewsResult("", title="No URL"),
                ],
            )
        )

    async def test_toolkit_defaults_and_custom_api_url(self, respx_mock: MockRouter) -> None:
        toolkit = FirecrawlToolkit(api_key="fc-test", api_url="https://example.test", limit=2, scrape_results=True)
        respx_mock.post().respond(json={"success": True, "data": {"web": [{"markdown": "# Intro"}]}})

        result = await invoke(toolkit, "firecrawl_search", {"query": "AG2"})

        _assert_post(
            respx_mock,
            "search",
            {"query": "AG2", "limit": 2, "scrapeOptions": _scrape_options()},
            api_url="https://example.test",
        )
        assert result == ToolResult(
            FirecrawlSearchResponse(query="AG2", web=[FirecrawlSearchResult("", position=1, markdown="# Intro")])
        )

    @pytest.mark.parametrize(
        ("limit", "web_text", "news_text", "cut"),
        [
            (None, "# AG2\nFull page", "# AG2 1.1", False),
            (10_000, "# AG2\nFull page", "# AG2 1.1", False),
            (5, "# AG2", "# AG2", True),
        ],
    )
    async def test_scraped_pages_ranked_per_source(
        self,
        toolkit: FirecrawlToolkit,
        respx_mock: MockRouter,
        limit: int | None,
        web_text: str,
        news_text: str,
        cut: bool,
    ) -> None:
        search = toolkit.search(sources=["web", "news"], scrape_results=True, max_characters=limit)
        respx_mock.post().respond(
            json={
                "success": True,
                "data": {
                    "web": [
                        {
                            "position": 4,
                            "markdown": "# AG2\nFull page",
                            "metadata": {
                                "title": "AG2",
                                "description": "Agent framework",
                                "sourceURL": "https://ag2.ai",
                                "url": "https://ag2.ai/",
                            },
                        },
                        {"markdown": "Short", "metadata": {"sourceURL": "https://ag2.ai/docs"}},
                    ],
                    "news": [
                        {
                            "position": 9,
                            "snippet": "Search snippet",
                            "date": "yesterday",
                            "markdown": "# AG2 1.1",
                            "metadata": {
                                "title": "AG2 1.1 released",
                                "description": "Release notes.",
                                "sourceURL": "https://news.example/ag2",
                            },
                        }
                    ],
                },
            }
        )

        result = await invoke(search, "firecrawl_search", {"query": "AG2"})

        _assert_post(
            respx_mock,
            "search",
            {"query": "AG2", "sources": [{"type": "web"}, {"type": "news"}], "scrapeOptions": _scrape_options()},
        )
        assert result == ToolResult(
            FirecrawlSearchResponse(
                query="AG2",
                web=[
                    FirecrawlSearchResult(
                        "https://ag2.ai/",
                        title="AG2",
                        description="Agent framework",
                        position=1,
                        markdown=web_text,
                        truncated=cut,
                    ),
                    FirecrawlSearchResult("https://ag2.ai/docs", position=2, markdown="Short"),
                ],
                news=[
                    FirecrawlNewsResult(
                        "https://news.example/ag2",
                        title="AG2 1.1 released",
                        snippet="Release notes.",
                        position=1,
                        markdown=news_text,
                        truncated=cut,
                    )
                ],
            )
        )

    async def test_variable_search_and_scrape_options(self, toolkit: FirecrawlToolkit, respx_mock: MockRouter) -> None:
        search = toolkit.search(
            limit=Variable("max_results"),
            country=Variable(),
            scrape_results=Variable("read_pages"),
            scrape_only_main_content=False,
            scrape_max_age=0,
        )
        respx_mock.post().respond(json={"success": True, "data": {"web": []}})

        result = await invoke(
            search,
            "firecrawl_search",
            {"query": "AG2"},
            variables={"max_results": 4, "country": "US", "read_pages": True},
        )

        _assert_post(
            respx_mock,
            "search",
            {
                "query": "AG2",
                "limit": 4,
                "country": "US",
                "scrapeOptions": _scrape_options(onlyMainContent=False, maxAge=0),
            },
        )
        assert result == ToolResult(FirecrawlSearchResponse(query="AG2"))

    @pytest.mark.parametrize("query", ["", "   "])
    async def test_empty_query(self, toolkit: FirecrawlToolkit, respx_mock: MockRouter, query: str) -> None:
        with pytest.raises(ValueError, match="Query cannot be empty"):
            await invoke(toolkit.search(), "firecrawl_search", {"query": query})
        assert not respx_mock.calls

    async def test_missing_variable(self, toolkit: FirecrawlToolkit, respx_mock: MockRouter) -> None:
        with pytest.raises(KeyError, match="limit"):
            await invoke(toolkit.search(limit=Variable()), "firecrawl_search", {"query": "AG2"})
        assert not respx_mock.calls


class TestDomainFilters:
    def test_conflict_at_construction(self, toolkit: FirecrawlToolkit) -> None:
        with pytest.raises(ValueError, match="include_domains and exclude_domains cannot both be set"):
            toolkit.search(include_domains=["ag2.ai"], exclude_domains=["example.com"])

    @pytest.mark.asyncio
    async def test_conflict_at_execution(self, toolkit: FirecrawlToolkit, respx_mock: MockRouter) -> None:
        search = toolkit.search(include_domains=Variable(), exclude_domains=Variable())

        with pytest.raises(ValueError, match="include_domains and exclude_domains cannot both be set"):
            await invoke(
                search,
                "firecrawl_search",
                {"query": "AG2"},
                variables={"include_domains": ["ag2.ai"], "exclude_domains": ["example.com"]},
            )
        assert not respx_mock.calls


@pytest.mark.asyncio
class TestScrape:
    @pytest.mark.parametrize(
        ("limit", "markdown", "html", "links", "cut"),
        [
            (None, "# AG2\nFull text", "<h1>AG2</h1>", ["https://a.io", "https://b.io"], False),
            (4, "# AG", "<h1>", [], True),
            (20, "# AG2\nFull text", "<h1>AG2</h1>", ["https://a.io"], True),
            (24, "# AG2\nFull text", "<h1>AG2</h1>", ["https://a.io", "https://b.io"], False),
        ],
    )
    async def test_metadata_and_per_format_limits(
        self, respx_mock: MockRouter, limit: int | None, markdown: str, html: str, links: list[str], cut: bool
    ) -> None:
        toolkit = FirecrawlToolkit(api_key="fc-test", formats=["markdown", "html", "links"], max_characters=limit)
        respx_mock.post().respond(
            json={
                "success": True,
                "data": {
                    "markdown": "# AG2\nFull text",
                    "html": "<h1>AG2</h1>",
                    "links": ["https://a.io", "https://b.io"],
                    "metadata": {
                        "title": "AG2",
                        "description": "Agent framework",
                        "language": "en",
                        "sourceURL": "https://ag2.ai",
                        "url": "https://ag2.ai/",
                        "statusCode": 200,
                    },
                },
            }
        )

        result = await invoke(toolkit, "firecrawl_scrape", {"url": "https://ag2.ai"})

        _assert_post(respx_mock, "scrape", {"url": "https://ag2.ai", "formats": ["markdown", "html", "links"]})
        assert result == ToolResult(
            FirecrawlScrapeResult(
                "https://ag2.ai/",
                title="AG2",
                description="Agent framework",
                language="en",
                status_code=200,
                markdown=markdown,
                html=html,
                links=links,
                truncated=cut,
            )
        )

    async def test_toolkit_scrape_options(self, respx_mock: MockRouter) -> None:
        toolkit = FirecrawlToolkit(api_key="fc-test", formats=["html"], only_main_content=False)
        respx_mock.post().respond(
            json={"success": True, "data": {"html": "<p>Text</p>", "metadata": {"sourceURL": "https://ag2.ai"}}}
        )

        result = await invoke(toolkit, "firecrawl_scrape", {"url": "http://ag2.ai"})

        _assert_post(respx_mock, "scrape", {"url": "http://ag2.ai", "formats": ["html"], "onlyMainContent": False})
        assert result == ToolResult(FirecrawlScrapeResult("https://ag2.ai", html="<p>Text</p>"))

    async def test_page_request_options(self, toolkit: FirecrawlToolkit, respx_mock: MockRouter) -> None:
        scrape = toolkit.scrape(
            formats=["markdown", "links"],
            only_main_content=False,
            include_tags=["article"],
            exclude_tags=["nav"],
            headers={"Accept-Language": "en"},
            wait_for=1000,
            mobile=True,
            proxy="auto",
            block_ads=False,
            max_age=0,
            store_in_cache=False,
            timeout=20_000,
        )
        respx_mock.post().respond(json={"success": True, "data": {"markdown": "Hello"}})

        result = await invoke(scrape, "firecrawl_scrape", {"url": "https://ag2.ai"})

        _assert_post(
            respx_mock,
            "scrape",
            {
                "url": "https://ag2.ai",
                "formats": ["markdown", "links"],
                "onlyMainContent": False,
                "includeTags": ["article"],
                "excludeTags": ["nav"],
                "headers": {"Accept-Language": "en"},
                "waitFor": 1000,
                "mobile": True,
                "proxy": "auto",
                "blockAds": False,
                "maxAge": 0,
                "storeInCache": False,
                "timeout": 20_000,
            },
        )
        assert result == ToolResult(FirecrawlScrapeResult("https://ag2.ai", markdown="Hello"))

    async def test_variable_options_and_limits(self, toolkit: FirecrawlToolkit, respx_mock: MockRouter) -> None:
        scrape = toolkit.scrape(formats=Variable("scrape_formats"), max_age=Variable(), max_characters=Variable())
        respx_mock.post().respond(json={"success": True, "data": {"markdown": "# AG2", "html": "<h1>AG2</h1>"}})

        result = await invoke(
            scrape,
            "firecrawl_scrape",
            {"url": "https://ag2.ai"},
            variables={"scrape_formats": ["markdown", "html"], "max_age": 0, "max_characters": 3},
        )

        _assert_post(respx_mock, "scrape", {"url": "https://ag2.ai", "formats": ["markdown", "html"], "maxAge": 0})
        assert result == ToolResult(FirecrawlScrapeResult("https://ag2.ai", markdown="# A", html="<h1", truncated=True))

    async def test_missing_variable(self, toolkit: FirecrawlToolkit, respx_mock: MockRouter) -> None:
        with pytest.raises(KeyError, match="formats"):
            await invoke(toolkit.scrape(formats=Variable()), "firecrawl_scrape", {"url": "https://ag2.ai"})
        assert not respx_mock.calls

    @pytest.mark.parametrize(
        "url", ["file:///etc/passwd", "javascript:alert(1)", "data:text/plain,hello", "", "ag2.ai"]
    )
    async def test_unsafe_scheme_returns_error(
        self, toolkit: FirecrawlToolkit, respx_mock: MockRouter, url: str
    ) -> None:
        result = await invoke(toolkit, "firecrawl_scrape", {"url": url})

        assert result == ToolResult({"error": f"Only http/https URLs are supported; rejected: {url!r}"})
        assert not respx_mock.calls


@dataclass
class ResponseBody(httpx.AsyncByteStream):
    outcome: bytes | httpx.ReadTimeout | Gate
    closed: bool = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if isinstance(self.outcome, Gate):
            await self.outcome.pause()
            pytest.fail("Expected the in-flight read to be cancelled")
        if isinstance(self.outcome, httpx.ReadTimeout):
            raise self.outcome
        yield self.outcome

    async def aclose(self) -> None:
        self.closed = True


@contextmanager
def _expect_stream_close(
    router: MockRouter, endpoint: str, outcome: httpx.Response | httpx.ReadTimeout | Gate
) -> Generator[None]:
    # The SDK doesn't expose its client. Observe release of the actual response body at the HTTP boundary.
    if isinstance(outcome, httpx.Response):
        stream = ResponseBody(outcome.content)
        status = outcome.status_code
    else:
        stream = ResponseBody(outcome)
        status = 200
    router.post(f"https://api.firecrawl.dev/v2/{endpoint}").mock(return_value=httpx.Response(status, stream=stream))
    yield
    assert stream.closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint", "arguments"), [("search", {"query": "AG2"}), ("scrape", {"url": "https://ag2.ai"})]
)
class TestResponseLifecycle:
    @pytest.mark.parametrize("standalone", [False, True])
    async def test_success(
        self,
        toolkit: FirecrawlToolkit,
        respx_mock: MockRouter,
        endpoint: str,
        arguments: dict[str, str],
        standalone: bool,
    ) -> None:
        tool = toolkit.search() if endpoint == "search" else toolkit.scrape()
        response = httpx.Response(200, json={"success": True, "data": {}})

        with _expect_stream_close(respx_mock, endpoint, response):
            result = await invoke(tool if standalone else toolkit, f"firecrawl_{endpoint}", arguments)

        _assert_post(respx_mock, endpoint, arguments)
        expected = (
            FirecrawlSearchResponse(query="AG2") if endpoint == "search" else FirecrawlScrapeResult("https://ag2.ai")
        )
        assert result == ToolResult(expected)

    @pytest.mark.parametrize(
        ("status", "message", "error"),
        [
            (401, "Invalid API key", UnauthorizedError),
            (402, "Insufficient credits", PaymentRequiredError),
            (502, "Bad gateway", FirecrawlError),
        ],
    )
    async def test_api_error(
        self,
        respx_mock: MockRouter,
        endpoint: str,
        arguments: dict[str, str],
        status: int,
        message: str,
        error: type[Exception],
    ) -> None:
        toolkit = FirecrawlToolkit(api_key="fc-test", http_timeout=7.5, max_retries=1)
        response = httpx.Response(status, json={"success": False, "error": message})

        with _expect_stream_close(respx_mock, endpoint, response), pytest.raises(error, match=message):
            await invoke(toolkit, f"firecrawl_{endpoint}", arguments)

        _assert_post(respx_mock, endpoint, arguments)
        request = respx_mock.calls.last.request
        assert request.extensions["timeout"] == httpx.Timeout(7.5).as_dict()

    async def test_invalid_timeout_before_request(
        self, toolkit: FirecrawlToolkit, respx_mock: MockRouter, endpoint: str, arguments: dict[str, str]
    ) -> None:
        tool = toolkit.search(timeout=0) if endpoint == "search" else toolkit.scrape(timeout=0)

        with pytest.raises(ValueError, match="Timeout must be positive"):
            await invoke(tool, f"firecrawl_{endpoint}", arguments)

        assert not respx_mock.calls

    async def test_invalid_json(
        self, toolkit: FirecrawlToolkit, respx_mock: MockRouter, endpoint: str, arguments: dict[str, str]
    ) -> None:
        with (
            _expect_stream_close(respx_mock, endpoint, httpx.Response(200, text="not JSON")),
            pytest.raises(json.JSONDecodeError),
        ):
            await invoke(toolkit, f"firecrawl_{endpoint}", arguments)

        _assert_post(respx_mock, endpoint, arguments)

    async def test_timeout(self, respx_mock: MockRouter, endpoint: str, arguments: dict[str, str]) -> None:
        toolkit = FirecrawlToolkit(api_key="fc-test", max_retries=1)
        with (
            _expect_stream_close(respx_mock, endpoint, httpx.ReadTimeout("Firecrawl timed out")),
            pytest.raises(httpx.ReadTimeout, match="Firecrawl timed out"),
        ):
            await invoke(toolkit, f"firecrawl_{endpoint}", arguments)

        _assert_post(respx_mock, endpoint, arguments)

    async def test_cancellation(
        self, toolkit: FirecrawlToolkit, respx_mock: MockRouter, endpoint: str, arguments: dict[str, str]
    ) -> None:
        gate = Gate()

        with _expect_stream_close(respx_mock, endpoint, gate):
            task = asyncio.create_task(invoke(toolkit, f"firecrawl_{endpoint}", arguments))
            try:
                await gate.wait_until_running()
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

        assert gate.cancelled


def test_sdk_releases_connections() -> None:
    # Keep proxy settings and credentials out of the loopback transport test.
    run_module("test.extensions.tools.search._firecrawl_cleanup")


if __name__ == "__main__":
    asyncio.run(_check_optional_api_key())
