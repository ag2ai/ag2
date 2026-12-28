# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import httpx
import pytest
from dirty_equals import IsPartialDict

pytest.importorskip("respx")

from respx import MockRouter, Route

from ag2 import Agent, Context, Variable
from ag2.events import ToolCallEvent
from ag2.extensions.tools.search import SerplySearchToolkit
from ag2.extensions.tools.search.serply import (
    SerplyNewsResult,
    SerplyNewsSearchResponse,
    SerplyScholarResult,
    SerplyScholarSearchResponse,
    SerplyWebResult,
    SerplyWebSearchResponse,
)
from ag2.testing import TestConfig
from ag2.tools import ToolResult

from ._helpers import functions, invoke


@pytest.fixture
def toolkit() -> SerplySearchToolkit:
    return SerplySearchToolkit(api_key="test-key")


def _assert_request(
    route: Route,
    path: str,
    params: dict[str, str],
    *,
    region: str | None = None,
    base_url: str = "https://api.serply.io",
    timeout: float = 60.0,
) -> None:
    assert route.call_count == 1
    request = route.calls.last.request
    assert request.method == "GET"
    assert request.url.copy_with(query=None) == httpx.URL(base_url + path)
    assert request.url.params == httpx.QueryParams(params)
    assert request.headers["X-Api-Key"] == "test-key"
    assert request.headers["User-Agent"] == "ag2-serply-extension"
    assert request.headers.get("X-Proxy-Location") == region
    assert request.content == b""
    assert request.extensions["timeout"] == httpx.Timeout(timeout).as_dict()


def test_empty_api_key_raises_at_construction() -> None:
    with pytest.raises(ValueError, match="api_key is required"):
        SerplySearchToolkit(api_key="")


@pytest.mark.asyncio
class TestSchema:
    async def test_only_query_is_exposed(self, toolkit: SerplySearchToolkit, context: Context) -> None:
        web, news, scholar = await functions(toolkit, context)

        assert (web.name, news.name, scholar.name) == (
            "serply_web_search",
            "serply_news_search",
            "serply_scholar_search",
        )
        for definition, subject in ((web, "web"), (news, "news"), (scholar, "academic")):
            assert definition.parameters == {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": IsPartialDict({"type": "string", "description": f"The {subject} search query string."})
                },
            }

    async def test_custom_scholar_tool(
        self, toolkit: SerplySearchToolkit, context: Context, respx_mock: MockRouter
    ) -> None:
        scholar = toolkit.scholar(
            name="find_papers", description="Find academic papers.", proxy_location=Variable("region")
        )
        [definition] = await functions(scholar, context)
        assert (definition.name, definition.description) == ("find_papers", "Find academic papers.")
        route = respx_mock.get().respond(json={"articles": []})

        result = await invoke(scholar, "find_papers", {"query": "AG2"}, variables={"region": "DE"})

        _assert_request(route, "/v1/scholar/", {"q": "AG2"}, region="DE")
        assert result == ToolResult(SerplyScholarSearchResponse("AG2"))


@pytest.mark.asyncio
class TestWebSearch:
    async def test_ranked_results_and_query_encoding(
        self, toolkit: SerplySearchToolkit, respx_mock: MockRouter
    ) -> None:
        query = "AG2 & C++ #café"
        route = respx_mock.get().respond(
            json={
                "results": [
                    {
                        "title": "AG2 docs",
                        "link": "https://docs.ag2.ai",
                        "description": "AG2 documentation.",
                        "position": 1,
                        "metadata": {"display_url": "docs.ag2.ai"},
                    },
                    "not-a-result",
                    {"title": "No description", "link": "https://example.com"},
                    {"title": 1, "link": None, "description": [], "position": True},
                ],
                "related_searches": [],
            }
        )

        result = await invoke(toolkit, "serply_web_search", {"query": query})

        _assert_request(route, "/v1/search/", {"q": query})
        assert result == ToolResult(
            SerplyWebSearchResponse(
                query,
                [
                    SerplyWebResult("AG2 docs", "https://docs.ag2.ai", "AG2 documentation.", position=1),
                    SerplyWebResult("No description", "https://example.com"),
                    SerplyWebResult("", ""),
                ],
            )
        )

    @pytest.mark.parametrize("payload", [["unexpected"], {}, {"results": []}, {"results": "not a list"}])
    async def test_empty_or_malformed_results(
        self, toolkit: SerplySearchToolkit, respx_mock: MockRouter, payload: object
    ) -> None:
        route = respx_mock.get().respond(json=payload)

        result = await invoke(toolkit, "serply_web_search", {"query": "AG2"})

        _assert_request(route, "/v1/search/", {"q": "AG2"})
        assert result == ToolResult(SerplyWebSearchResponse("AG2"))

    async def test_selected_tool_resolves_runtime_options(
        self, toolkit: SerplySearchToolkit, respx_mock: MockRouter
    ) -> None:
        search = toolkit.web(gl=Variable(), num=Variable("result_limit"), hl=Variable(default="en"))
        route = respx_mock.get().respond(json={"results": []})

        result = await invoke(search, "serply_web_search", {"query": "AG2"}, variables={"gl": "de", "result_limit": 10})

        _assert_request(route, "/v1/search/", {"q": "AG2", "num": "10", "gl": "de", "hl": "en"})
        assert result == ToolResult(SerplyWebSearchResponse("AG2"))

    async def test_missing_variable_fails_before_request(
        self, toolkit: SerplySearchToolkit, respx_mock: MockRouter
    ) -> None:
        search = toolkit.web(num=Variable("result_limit"))
        with pytest.raises(KeyError, match="result_limit"):
            await invoke(search, "serply_web_search", {"query": "AG2"})
        assert not respx_mock.calls.called


@pytest.mark.asyncio
class TestNewsSearch:
    async def test_resolves_cap_and_truncates_valid_articles_only(
        self, toolkit: SerplySearchToolkit, respx_mock: MockRouter
    ) -> None:
        news = toolkit.news(num=Variable("cap"), gl="us")
        route = respx_mock.get().respond(
            json={
                "entries": [
                    {
                        "title": "AG2 released",
                        "link": "https://news.example.com/ag2",
                        "published": "Wed, 26 Aug 2026 12:00:00 GMT",
                        "source": {"href": "https://news.example.com", "title": "Example News"},
                    },
                    None,
                    {"title": "No source", "link": "https://example.com", "source": "unknown"},
                    {"title": "Outside the cap"},
                ]
            }
        )

        result = await invoke(news, "serply_news_search", {"query": "AG2"}, variables={"cap": 2})

        _assert_request(route, "/v1/news/", {"q": "AG2", "gl": "us"})
        assert result == ToolResult(
            SerplyNewsSearchResponse(
                "AG2",
                [
                    SerplyNewsResult(
                        "AG2 released", "https://news.example.com/ag2", "Wed, 26 Aug 2026 12:00:00 GMT", "Example News"
                    ),
                    SerplyNewsResult("No source", "https://example.com"),
                ],
            )
        )

    @pytest.mark.parametrize(("num", "expected"), [(None, 10), (3, 3), (0, 10), (-1, 10)])
    async def test_caps_feed_without_sending_num(self, respx_mock: MockRouter, num: int | None, expected: int) -> None:
        toolkit = SerplySearchToolkit(api_key="test-key", num=num)
        entries = [{"title": f"Article {i}", "link": f"https://news.example.com/{i}"} for i in range(60)]
        route = respx_mock.get().respond(json={"entries": entries})

        result = await invoke(toolkit, "serply_news_search", {"query": "AG2"})

        _assert_request(route, "/v1/news/", {"q": "AG2"})
        articles = [SerplyNewsResult(f"Article {i}", f"https://news.example.com/{i}") for i in range(expected)]
        assert result == ToolResult(SerplyNewsSearchResponse("AG2", articles))


@pytest.mark.asyncio
async def test_scholar_results_use_nested_metadata(toolkit: SerplySearchToolkit, respx_mock: MockRouter) -> None:
    route = respx_mock.get().respond(
        json={
            "articles": [
                {
                    "title": "JADE",
                    "link": "https://example.org/jade",
                    "author": {"names": "F. Bellifemine, A. Poggi", "authors": [{"name": "F. Bellifemine"}]},
                    "doc": {"link": "https://example.org/jade.pdf", "type": "PDF"},
                    "extras": {"citations": {"count": 986, "link": "https://example.org/cites"}},
                },
                {"title": "Untracked paper", "link": "https://example.org/paper"},
                {"title": "Bad count", "author": [], "doc": None, "extras": {"citations": {"count": True}}},
                {"title": "New paper", "extras": {"citations": {"count": 0}}},
            ]
        }
    )

    result = await invoke(toolkit.scholar(), "serply_scholar_search", {"query": "agent frameworks"})

    _assert_request(route, "/v1/scholar/", {"q": "agent frameworks"})
    assert result == ToolResult(
        SerplyScholarSearchResponse(
            "agent frameworks",
            [
                SerplyScholarResult(
                    "JADE",
                    "https://example.org/jade",
                    authors="F. Bellifemine, A. Poggi",
                    pdf_link="https://example.org/jade.pdf",
                    citations=986,
                ),
                SerplyScholarResult("Untracked paper", "https://example.org/paper"),
                SerplyScholarResult("Bad count", ""),
                SerplyScholarResult("New paper", "", citations=0),
            ],
        )
    )


@pytest.mark.asyncio
class TestConnection:
    @pytest.mark.parametrize(
        ("name", "path", "response"),
        [
            ("serply_web_search", "/v1/search/", SerplyWebSearchResponse),
            ("serply_news_search", "/v1/news/", SerplyNewsSearchResponse),
            ("serply_scholar_search", "/v1/scholar/", SerplyScholarSearchResponse),
        ],
    )
    async def test_toolkit_defaults(
        self,
        respx_mock: MockRouter,
        name: str,
        path: str,
        response: type[SerplyWebSearchResponse | SerplyNewsSearchResponse | SerplyScholarSearchResponse],
    ) -> None:
        toolkit = SerplySearchToolkit(api_key="test-key", num=5, gl="us", hl="en", proxy_location="US")
        route = respx_mock.get().respond(json={})

        result = await invoke(toolkit, name, {"query": "AG2"})

        params = {"q": "AG2", "gl": "us", "hl": "en"}
        if name != "serply_news_search":
            params["num"] = "5"
        _assert_request(route, path, params, region="US")
        assert result == ToolResult(response("AG2"))

    @pytest.mark.parametrize("suffix", ["/", "//"])
    async def test_custom_connection_settings(self, respx_mock: MockRouter, suffix: str) -> None:
        base_url = "https://gateway.example.com/serply"
        toolkit = SerplySearchToolkit(
            api_key="test-key",
            base_url=base_url + suffix,
            timeout=7.5,
            proxy="http://proxy.example.com:3128",
            verify=False,
        )
        route = respx_mock.get().respond(json={"results": []})

        result = await invoke(toolkit, "serply_web_search", {"query": "AG2"})

        _assert_request(route, "/v1/search/", {"q": "AG2"}, base_url=base_url, timeout=7.5)
        assert result == ToolResult(SerplyWebSearchResponse("AG2"))


@pytest.mark.asyncio
class TestErrors:
    async def test_http_error_preserves_response(self, toolkit: SerplySearchToolkit, respx_mock: MockRouter) -> None:
        route = respx_mock.get().respond(401, json={"detail": "Invalid API key"})
        # TrackingConfig cannot deepcopy HTTPStatusError's keyword-only request and response.
        call = ToolCallEvent("serply_web_search", arguments='{"query":"AG2"}')
        agent = Agent("search", config=TestConfig(call, "done"), tools=[toolkit])

        with pytest.raises(httpx.HTTPStatusError) as error:
            await agent.ask("search")

        _assert_request(route, "/v1/search/", {"q": "AG2"})
        assert error.value.response.status_code == 401
        assert error.value.response.json() == {"detail": "Invalid API key"}

    @pytest.mark.parametrize("body", ["", '{"entries":'])
    async def test_invalid_json(self, toolkit: SerplySearchToolkit, respx_mock: MockRouter, body: str) -> None:
        route = respx_mock.get().respond(text=body)
        with pytest.raises(json.JSONDecodeError):
            await invoke(toolkit, "serply_news_search", {"query": "AG2"})
        _assert_request(route, "/v1/news/", {"q": "AG2"})

    async def test_timeout_is_not_retried(self, toolkit: SerplySearchToolkit, respx_mock: MockRouter) -> None:
        route = respx_mock.get().mock(side_effect=httpx.ReadTimeout("read timed out"))
        with pytest.raises(httpx.ReadTimeout, match="read timed out"):
            await invoke(toolkit, "serply_scholar_search", {"query": "AG2"})
        _assert_request(route, "/v1/scholar/", {"q": "AG2"})
