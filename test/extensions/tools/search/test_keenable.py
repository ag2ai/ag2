# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import sys

import httpx
import pytest
from dirty_equals import IsPartialDict

pytest.importorskip("respx")

from respx import MockRouter, Route

from ag2 import Agent, Context, Variable
from ag2.events import ToolCallEvent
from ag2.extensions.tools.search import KeenableSearchToolkit
from ag2.extensions.tools.search.keenable import KeenableFetchResult, KeenableSearchResponse, KeenableSearchResult
from ag2.testing import TestConfig
from ag2.tools import ToolResult
from test.extensions._helpers import run_module

from ._helpers import functions, invoke


@pytest.fixture
def toolkit() -> KeenableSearchToolkit:
    return KeenableSearchToolkit(api_key="test-key")


def _assert_search(
    route: Route,
    query: str,
    *,
    key: str | None = "test-key",
    base_url: str = "https://api.keenable.ai",
    **options: object,
) -> None:
    assert route.call_count == 1
    request = route.calls.last.request
    path = "/v1/search/public" if key is None else "/v1/search"
    assert request.method == "POST"
    assert request.url == httpx.URL(base_url + path)
    assert request.headers["X-Keenable-Title"] == "ag2"
    assert request.headers.get("X-API-Key") == key
    assert request.headers["Content-Type"] == "application/json"
    assert json.loads(request.content) == {"query": query, "snippet_max_length": 1000, **options}


def _assert_fetch(route: Route, url: str, *, key: str | None = "test-key") -> None:
    assert route.call_count == 1
    request = route.calls.last.request
    path = "/v1/fetch/public" if key is None else "/v1/fetch"
    assert request.method == "GET"
    assert request.url == httpx.URL("https://api.keenable.ai" + path, params={"url": url})
    assert request.headers["X-Keenable-Title"] == "ag2"
    assert request.headers.get("X-API-Key") == key
    assert request.content == b""


async def _http_error(toolkit: KeenableSearchToolkit, call: ToolCallEvent) -> httpx.HTTPStatusError:
    # TrackingConfig cannot deepcopy HTTPStatusError's keyword-only request and response.
    agent = Agent("search", config=TestConfig(call, "done"), tools=[toolkit])
    with pytest.raises(httpx.HTTPStatusError) as exc:
        await agent.ask("search")
    return exc.value


@pytest.mark.parametrize("key", [None, "env-key"], ids=["keyless", "environment"])
def test_optional_credentials(key: str | None) -> None:
    run_module(__name__, key or "", env={"KEENABLE_API_KEY": key} if key else None)


async def _check_optional_credentials(key: str | None) -> None:
    with MockRouter() as router:
        toolkit = KeenableSearchToolkit()
        search = router.post().respond(json={"results": []})
        fetch = router.get().respond(json={"content": "# AG2"})
        url = "https://example.com/"

        assert await invoke(toolkit, "keenable_search", {"query": "AG2"}) == ToolResult(KeenableSearchResponse("AG2"))
        assert await invoke(toolkit, "keenable_fetch", {"url": url}) == ToolResult(
            KeenableFetchResult(url, content="# AG2")
        )
        _assert_search(search, "AG2", key=key)
        _assert_fetch(fetch, url, key=key)

    with MockRouter() as router:
        limited = router.post().respond(429, headers={"Retry-After": "30"}, json={"message": "Rate limit exceeded."})
        error = await _http_error(toolkit, ToolCallEvent("keenable_search", arguments='{"query":"AG2"}'))
        _assert_search(limited, "AG2", key=key)
        message = "Keenable API returned HTTP 429: Rate limit exceeded. (Retry-After: 30)"
        if key is None:
            message += " Set KEENABLE_API_KEY to raise the keyless rate limit."
        assert str(error) == message
        assert error.response.status_code == 429

    if key is not None:
        with MockRouter() as router:
            override = router.post().respond(json={})
            explicit = KeenableSearchToolkit(api_key="test-key")
            result = await invoke(explicit, "keenable_search", {"query": "AG2"})
            _assert_search(override, "AG2")
            assert result == ToolResult(KeenableSearchResponse("AG2"))


@pytest.mark.asyncio
class TestSchema:
    async def test_default_tools(self, toolkit: KeenableSearchToolkit, context: Context) -> None:
        search, fetch = await functions(toolkit, context)

        assert (search.name, fetch.name) == ("keenable_search", "keenable_fetch")
        assert search.parameters == {
            "type": "object",
            "required": ["query"],
            "properties": {"query": IsPartialDict({"type": "string", "description": "The search query string."})},
        }
        assert fetch.parameters == {
            "type": "object",
            "required": ["url"],
            "properties": {
                "url": IsPartialDict({"type": "string", "description": "The http or https URL of the page to fetch."})
            },
        }

    async def test_custom_fetch(self, toolkit: KeenableSearchToolkit, context: Context, respx_mock: MockRouter) -> None:
        fetch = toolkit.fetch(name="read_page", description="Read a web page.")
        [definition] = await functions(fetch, context)
        assert (definition.name, definition.description) == ("read_page", "Read a web page.")
        route = respx_mock.get().respond(json={"title": "Example", "content": "# Example"})
        url = "https://example.com"

        result = await invoke(fetch, "read_page", {"url": url})

        _assert_fetch(route, url)
        assert result == ToolResult(KeenableFetchResult(url, title="Example", content="# Example"))


@pytest.mark.asyncio
class TestSearch:
    async def test_preserves_rank_and_uses_description_only_as_fallback(
        self, toolkit: KeenableSearchToolkit, respx_mock: MockRouter
    ) -> None:
        route = respx_mock.post().respond(
            json={
                "query": "normalized",
                "results": [
                    {
                        "title": "AG2",
                        "url": "https://github.com/ag2ai/ag2",
                        "snippet": "Build AI agents.",
                        "description": "Not the snippet",
                        "acquired_at": "2026-09-13T02:40:48Z",
                    },
                    "not-a-result",
                    {
                        "title": "AG2 documentation",
                        "url": "https://docs.ag2.ai/",
                        "description": "",
                        "snippet": "Get started.",
                        "acquired_at": "2026-09-20T11:05:12Z",
                    },
                    {"title": "Example", "url": "https://example.com", "description": "From description"},
                    {"title": 42, "url": None, "snippet": [], "description": "Fallback", "acquired_at": False},
                ],
            }
        )

        result = await invoke(toolkit, "keenable_search", {"query": "AG2 agent framework"})

        _assert_search(route, "AG2 agent framework")
        assert result == ToolResult(
            KeenableSearchResponse(
                query="AG2 agent framework",
                results=[
                    KeenableSearchResult(
                        "AG2", "https://github.com/ag2ai/ag2", "Build AI agents.", "2026-09-13T02:40:48Z"
                    ),
                    KeenableSearchResult(
                        "AG2 documentation", "https://docs.ag2.ai/", "Get started.", "2026-09-20T11:05:12Z"
                    ),
                    KeenableSearchResult("Example", "https://example.com", "From description"),
                    KeenableSearchResult("", "", "Fallback"),
                ],
            )
        )

    @pytest.mark.parametrize("payload", [["unexpected"], {}, {"results": []}, {"results": "not a list"}])
    async def test_empty_or_malformed_results(
        self, toolkit: KeenableSearchToolkit, respx_mock: MockRouter, payload: object
    ) -> None:
        route = respx_mock.post().respond(json=payload)

        result = await invoke(toolkit, "keenable_search", {"query": "AG2"})

        _assert_search(route, "AG2")
        assert result == ToolResult(KeenableSearchResponse("AG2"))

    async def test_toolkit_defaults(self, respx_mock: MockRouter) -> None:
        toolkit = KeenableSearchToolkit(
            api_key="test-key",
            max_results=5,
            site="docs.python.org",
            published_after="2026-01-01",
            snippet_max_length=500,
        )
        route = respx_mock.post().respond(json={"results": []})

        result = await invoke(toolkit, "keenable_search", {"query": "asyncio"})

        _assert_search(
            route,
            "asyncio",
            max_results=5,
            site="docs.python.org",
            published_after="2026-01-01",
            snippet_max_length=500,
        )
        assert result == ToolResult(KeenableSearchResponse("asyncio"))

    async def test_selected_search_resolves_variables(
        self, toolkit: KeenableSearchToolkit, context: Context, respx_mock: MockRouter
    ) -> None:
        search = toolkit.search(
            name="find_docs",
            description="Find documentation.",
            site=Variable(),
            max_results=Variable("limit"),
            published_after=Variable("since"),
            snippet_max_length=Variable("snippet_len"),
        )
        [definition] = await functions(search, context)
        assert (definition.name, definition.description) == ("find_docs", "Find documentation.")
        route = respx_mock.post().respond(json={})

        result = await invoke(
            search,
            "find_docs",
            {"query": "AG2"},
            variables={"site": "github.com", "limit": 3, "since": "2026-02-01", "snippet_len": 250},
        )

        _assert_search(
            route, "AG2", site="github.com", max_results=3, published_after="2026-02-01", snippet_max_length=250
        )
        assert result == ToolResult(KeenableSearchResponse("AG2"))

    async def test_missing_variable_fails_before_request(
        self, toolkit: KeenableSearchToolkit, respx_mock: MockRouter
    ) -> None:
        search = toolkit.search(max_results=Variable("limit"))
        with pytest.raises(KeyError, match="limit"):
            await invoke(search, "keenable_search", {"query": "AG2"})
        assert not respx_mock.calls.called

    async def test_custom_connection_settings(self, respx_mock: MockRouter) -> None:
        toolkit = KeenableSearchToolkit(
            api_key="test-key",
            base_url="https://gateway.example.com/keenable//",
            timeout=7.5,
            proxy="http://proxy.example.com:3128",
            verify=False,
        )
        route = respx_mock.post().respond(json={})

        result = await invoke(toolkit, "keenable_search", {"query": "AG2"})

        _assert_search(route, "AG2", base_url="https://gateway.example.com/keenable")
        request = route.calls.last.request
        assert request.extensions["timeout"] == httpx.Timeout(7.5).as_dict()
        assert result == ToolResult(KeenableSearchResponse("AG2"))


@pytest.mark.asyncio
class TestFetch:
    async def test_encodes_url_and_returns_canonical_page(
        self, toolkit: KeenableSearchToolkit, respx_mock: MockRouter
    ) -> None:
        url = "https://example.com/a page?q=AG2+tools&lang=fr#résumé"
        route = respx_mock.get().respond(
            json={
                "url": "https://example.com/article",
                "title": "AG2",
                "content": "# Introduction\nBuild AI agents.",
                "author": "Example author",
                "published_at": 1790359578,
            }
        )

        result = await invoke(toolkit, "keenable_fetch", {"url": url})

        _assert_fetch(route, url)
        assert result == ToolResult(
            KeenableFetchResult(
                url="https://example.com/article",
                title="AG2",
                content="# Introduction\nBuild AI agents.",
                author="Example author",
                published_at="2026-09-25T18:06:18+00:00",
            )
        )

    @pytest.mark.parametrize(
        ("published_at", "expected"),
        [
            ("2026-09-25", "2026-09-25"),
            (0.25, "1970-01-01T00:00:00.250000+00:00"),
            (True, ""),
            (10**20, ""),
            (None, ""),
        ],
    )
    async def test_published_at(
        self, toolkit: KeenableSearchToolkit, respx_mock: MockRouter, published_at: object, expected: str
    ) -> None:
        url = "https://example.com"
        route = respx_mock.get().respond(json={"content": "# Example", "published_at": published_at})

        result = await invoke(toolkit, "keenable_fetch", {"url": url})

        _assert_fetch(route, url)
        assert result == ToolResult(KeenableFetchResult(url, content="# Example", published_at=expected))

    @pytest.mark.parametrize("payload", [[], {}, {"url": False, "title": [], "content": 10, "author": {}}])
    async def test_empty_or_malformed_page(
        self, toolkit: KeenableSearchToolkit, respx_mock: MockRouter, payload: object
    ) -> None:
        url = "https://example.com"
        route = respx_mock.get().respond(json=payload)

        result = await invoke(toolkit, "keenable_fetch", {"url": url})

        _assert_fetch(route, url)
        assert result == ToolResult(KeenableFetchResult(url))


@pytest.mark.asyncio
class TestErrors:
    async def test_fetch_includes_api_message(self, toolkit: KeenableSearchToolkit, respx_mock: MockRouter) -> None:
        url = "https://example.com/missing"
        route = respx_mock.get().respond(
            404, json={"error": "Not found", "message": "The page does not exist at this URL."}
        )

        error = await _http_error(toolkit, ToolCallEvent("keenable_fetch", arguments=json.dumps({"url": url})))

        _assert_fetch(route, url)
        assert error.response.status_code == 404
        assert str(error) == "Keenable API returned HTTP 404: The page does not exist at this URL."

    @pytest.mark.parametrize(
        ("status", "body", "expected"),
        [
            (401, "Unauthorized", "Keenable API returned HTTP 401"),
            (429, '["slow down"]', "Keenable API returned HTTP 429"),
            (503, '{"message": 500}', "Keenable API returned HTTP 503"),
        ],
    )
    async def test_unusable_detail_never_exposes_key(
        self, toolkit: KeenableSearchToolkit, respx_mock: MockRouter, status: int, body: str, expected: str
    ) -> None:
        route = respx_mock.post().respond(status, text=body)

        error = await _http_error(toolkit, ToolCallEvent("keenable_search", arguments='{"query":"AG2"}'))

        _assert_search(route, "AG2")
        assert error.request.url == httpx.URL("https://api.keenable.ai/v1/search")
        assert error.response.status_code == status
        assert error.response.text == body
        assert str(error) == expected

    @pytest.mark.parametrize("body", ["", '{"results":'])
    async def test_malformed_json(self, toolkit: KeenableSearchToolkit, respx_mock: MockRouter, body: str) -> None:
        route = respx_mock.post().respond(text=body)
        with pytest.raises(json.JSONDecodeError):
            await invoke(toolkit, "keenable_search", {"query": "AG2"})
        _assert_search(route, "AG2")

    async def test_fetch_timeout_is_not_retried(self, toolkit: KeenableSearchToolkit, respx_mock: MockRouter) -> None:
        route = respx_mock.get().mock(side_effect=httpx.ReadTimeout("read timed out"))
        url = "https://example.com"
        with pytest.raises(httpx.ReadTimeout, match="read timed out"):
            await invoke(toolkit, "keenable_fetch", {"url": url})
        _assert_fetch(route, url)
        request = route.calls.last.request
        assert request.extensions["timeout"] == httpx.Timeout(60).as_dict()


if __name__ == "__main__":
    asyncio.run(_check_optional_credentials(sys.argv[1] or None))
