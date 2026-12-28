# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import httpx
import pytest
from dirty_equals import IsPartialDict
from pydantic import ValidationError

pytest.importorskip("tinyfish")
pytest.importorskip("respx")

from respx import MockRouter, Route
from tinyfish import APITimeoutError, AuthenticationError, SDKError

from ag2 import Agent, Context, Variable
from ag2.events import ToolCallEvent
from ag2.extensions.tools.search import TinyFishSearchToolkit
from ag2.extensions.tools.search.tinyfish import (
    TinyFishFetchError,
    TinyFishFetchResponse,
    TinyFishFetchResult,
    TinyFishSearchResponse,
    TinyFishSearchResult,
)
from ag2.testing import TestConfig
from ag2.tools import ToolResult
from test.extensions._helpers import run_module

from ._helpers import functions, invoke

SEARCH_URL = "https://api.search.tinyfish.ai/"
FETCH_URL = "https://api.fetch.tinyfish.ai/"


@pytest.fixture
def toolkit() -> TinyFishSearchToolkit:
    return TinyFishSearchToolkit(api_key="test-key")


def _request(route: Route) -> httpx.Request:
    assert route.call_count == 1
    request = route.calls.last.request
    assert dict(request.headers) == IsPartialDict({
        "accept": "application/json",
        "content-type": "application/json",
        "x-api-key": "test-key",
        "x-tf-request-origin": "tinyfish-python",
    })
    return request


def _assert_search(route: Route, params: dict[str, str]) -> None:
    request = _request(route)
    assert request.method == "GET"
    assert request.url.copy_with(query=None) == httpx.URL(SEARCH_URL)
    assert request.url.params == httpx.QueryParams(params)
    assert request.content == b""


def _assert_fetch(route: Route, body: dict[str, object]) -> None:
    request = _request(route)
    assert request.method == "POST"
    assert request.url == httpx.URL(FETCH_URL)
    assert json.loads(request.content) == {**body, "api_integration": "ag2"}


@pytest.mark.asyncio
class TestSchema:
    async def test_only_query_and_urls_are_exposed(self, toolkit: TinyFishSearchToolkit, context: Context) -> None:
        search, fetch = await functions(toolkit, context)

        assert (search.name, fetch.name) == ("tinyfish_search", "tinyfish_fetch")
        assert search.parameters == {
            "type": "object",
            "required": ["query"],
            "properties": {"query": IsPartialDict({"type": "string", "description": "The search query string."})},
        }
        assert fetch.parameters == {
            "type": "object",
            "required": ["urls"],
            "properties": {"urls": IsPartialDict({"type": "array", "items": {"type": "string"}})},
        }

    async def test_custom_search(
        self, toolkit: TinyFishSearchToolkit, context: Context, respx_mock: MockRouter
    ) -> None:
        search = toolkit.search(name="web_search", description="Search the web.", location="US", language="en")
        [definition] = await functions(search, context)
        assert (definition.name, definition.description) == ("web_search", "Search the web.")
        route = respx_mock.get().respond(json={"query": "q", "results": [], "total_results": 0})

        result = await invoke(search, "web_search", {"query": "q"})

        _assert_search(route, {"query": "q", "location": "US", "language": "en"})
        assert result == ToolResult(TinyFishSearchResponse("q"))

    async def test_custom_fetch(self, toolkit: TinyFishSearchToolkit, context: Context, respx_mock: MockRouter) -> None:
        fetch = toolkit.fetch(name="read", description="Read pages.", format="html", links=True, image_links=True)
        [definition] = await functions(fetch, context)
        assert (definition.name, definition.description) == ("read", "Read pages.")
        route = respx_mock.post().respond(json={"results": [], "errors": []})

        result = await invoke(fetch, "read", {"urls": ["https://ag2.ai"]})

        _assert_fetch(route, {"urls": ["https://ag2.ai"], "format": "html", "links": True, "image_links": True})
        assert result == ToolResult(TinyFishFetchResponse())


@pytest.mark.asyncio
class TestSearch:
    async def test_ranked_results_and_query_encoding(
        self, toolkit: TinyFishSearchToolkit, respx_mock: MockRouter
    ) -> None:
        query = "AG2 & C++ #café"
        route = respx_mock.get().respond(
            json={
                "query": "AG2 framework",
                "total_results": 18,
                "results": [
                    {
                        "position": 1,
                        "site_name": "ag2.ai",
                        "title": "AG2 Framework",
                        "snippet": "An agent framework.",
                        "url": "https://ag2.ai",
                    },
                    {
                        "position": 2,
                        "site_name": "github.com",
                        "title": "GitHub - AG2",
                        "snippet": "Open source repo.",
                        "url": "https://github.com/ag2ai/ag2",
                    },
                ],
            }
        )

        result = await invoke(toolkit, "tinyfish_search", {"query": query})

        _assert_search(route, {"query": query})
        assert result == ToolResult(
            TinyFishSearchResponse(
                query="AG2 framework",
                total_results=18,
                results=[
                    TinyFishSearchResult(1, "ag2.ai", "AG2 Framework", "An agent framework.", "https://ag2.ai"),
                    TinyFishSearchResult(
                        2, "github.com", "GitHub - AG2", "Open source repo.", "https://github.com/ag2ai/ag2"
                    ),
                ],
            )
        )

    async def test_selected_tool_resolves_variables(
        self, toolkit: TinyFishSearchToolkit, respx_mock: MockRouter
    ) -> None:
        search = toolkit.search(location=Variable("user_location"), language=Variable())
        route = respx_mock.get().respond(json={"query": "q", "results": [], "total_results": 0})

        result = await invoke(
            search, "tinyfish_search", {"query": "q"}, variables={"user_location": "Québec", "language": "fr"}
        )

        _assert_search(route, {"query": "q", "location": "Québec", "language": "fr"})
        assert result == ToolResult(TinyFishSearchResponse("q"))

    async def test_retries_transient_error_at_custom_endpoint(self, respx_mock: MockRouter) -> None:
        toolkit = TinyFishSearchToolkit(api_key="test-key", base_url="https://gateway.test", max_retries=1)
        route = respx_mock.get("https://gateway.test/v1/search").mock(
            side_effect=[
                httpx.Response(503, json={"error": {"message": "Busy"}}),
                httpx.Response(200, json={"query": "q", "results": [], "total_results": 0}),
            ]
        )

        result = await invoke(toolkit, "tinyfish_search", {"query": "q"})

        assert route.call_count == 2
        for call in route.calls:
            assert call.request.url.params == httpx.QueryParams({"query": "q"})
            assert call.request.headers["x-api-key"] == "test-key"
        assert result == ToolResult(TinyFishSearchResponse("q"))

    async def test_blank_query_fails_before_request(
        self, toolkit: TinyFishSearchToolkit, respx_mock: MockRouter
    ) -> None:
        with pytest.raises(ValueError, match="query must be a non-empty string"):
            await invoke(toolkit, "tinyfish_search", {"query": "  "})
        assert not respx_mock.calls.called

    async def test_malformed_result(self, toolkit: TinyFishSearchToolkit, respx_mock: MockRouter) -> None:
        route = respx_mock.get().respond(json={"query": "q", "results": [None], "total_results": 1})

        with pytest.raises(ValidationError, match=r"results\.0"):
            await invoke(toolkit, "tinyfish_search", {"query": "q"})

        _assert_search(route, {"query": "q"})


@pytest.mark.asyncio
class TestFetch:
    async def test_page_metadata_omitted_links_and_per_url_errors(
        self, toolkit: TinyFishSearchToolkit, respx_mock: MockRouter
    ) -> None:
        urls = ["https://ag2.ai", "http://docs.example", "https://bad.example"]
        route = respx_mock.post().respond(
            json={
                "results": [
                    {
                        "url": "https://ag2.ai",
                        "final_url": "https://ag2.ai/",
                        "title": "AG2",
                        "description": "Agent framework",
                        "language": "en",
                        "author": "ag2ai",
                        "published_date": "2026-01-01",
                        "text": "# AG2\nFull text",
                        "format": "markdown",
                        "links": ["https://github.com/ag2ai/ag2"],
                        "image_links": ["https://ag2.ai/logo.png"],
                    },
                    {"url": "http://docs.example", "format": "markdown", "text": "# Docs"},
                ],
                "errors": [{"url": "https://bad.example", "error": "target_unreachable"}],
            }
        )

        result = await invoke(toolkit, "tinyfish_fetch", {"urls": urls})

        _assert_fetch(route, {"urls": urls})
        assert result == ToolResult(
            TinyFishFetchResponse(
                results=[
                    TinyFishFetchResult(
                        url="https://ag2.ai",
                        final_url="https://ag2.ai/",
                        title="AG2",
                        description="Agent framework",
                        language="en",
                        author="ag2ai",
                        published_date="2026-01-01",
                        text="# AG2\nFull text",
                        format="markdown",
                        links=["https://github.com/ag2ai/ag2"],
                        image_links=["https://ag2.ai/logo.png"],
                    ),
                    TinyFishFetchResult(url="http://docs.example", format="markdown", text="# Docs"),
                ],
                errors=[TinyFishFetchError(url="https://bad.example", error="target_unreachable")],
            )
        )

    async def test_selected_tool_resolves_variables(
        self, toolkit: TinyFishSearchToolkit, respx_mock: MockRouter
    ) -> None:
        fetch = toolkit.fetch(format=Variable("fetch_format"), links=Variable(), image_links=Variable(default=False))
        route = respx_mock.post().respond(json={"results": [], "errors": []})

        result = await invoke(
            fetch, "tinyfish_fetch", {"urls": ["https://ag2.ai"]}, variables={"fetch_format": "markdown", "links": True}
        )

        _assert_fetch(route, {"urls": ["https://ag2.ai"], "format": "markdown", "links": True, "image_links": False})
        assert result == ToolResult(TinyFishFetchResponse())

    async def test_sdk_rejects_explicit_null_link_arrays(
        self, toolkit: TinyFishSearchToolkit, respx_mock: MockRouter
    ) -> None:
        page = {"url": "https://ag2.ai", "format": "html", "links": None, "image_links": None}
        route = respx_mock.post().respond(json={"results": [page], "errors": []})

        with pytest.raises(ValidationError) as error:
            await invoke(toolkit, "tinyfish_fetch", {"urls": ["https://ag2.ai"]})

        _assert_fetch(route, {"urls": ["https://ag2.ai"]})
        assert [item["loc"] for item in error.value.errors()] == [
            ("results", 0, "links"),
            ("results", 0, "image_links"),
        ]

    async def test_rejects_entire_batch_for_non_http_schemes(
        self, toolkit: TinyFishSearchToolkit, respx_mock: MockRouter
    ) -> None:
        invalid = ["file:///etc/passwd", "javascript:alert(1)", "data:text/plain,hello"]

        result = await invoke(toolkit, "tinyfish_fetch", {"urls": ["https://ag2.ai", *invalid]})

        assert result == ToolResult({"error": f"Only http/https URLs are supported; rejected: {invalid}"})
        assert not respx_mock.calls.called

    @pytest.mark.parametrize(("count", "message"), [(0, "non-empty array"), (11, "at most 10 items")])
    async def test_batch_size_limits(
        self, toolkit: TinyFishSearchToolkit, respx_mock: MockRouter, count: int, message: str
    ) -> None:
        with pytest.raises(SDKError, match=message):
            await invoke(toolkit, "tinyfish_fetch", {"urls": ["https://ag2.ai"] * count})
        assert not respx_mock.calls.called


@pytest.mark.asyncio
class TestToolkitDefaults:
    async def test_search_and_fetch_options(self, respx_mock: MockRouter) -> None:
        toolkit = TinyFishSearchToolkit(api_key="test-key", location="US", language="en", format="markdown", links=True)
        search = respx_mock.get().respond(json={"query": "q", "results": [], "total_results": 0})
        fetch = respx_mock.post().respond(json={"results": [], "errors": []})

        search_result = await invoke(toolkit, "tinyfish_search", {"query": "q"})
        fetch_result = await invoke(toolkit, "tinyfish_fetch", {"urls": ["https://ag2.ai"]})

        _assert_search(search, {"query": "q", "location": "US", "language": "en"})
        _assert_fetch(fetch, {"urls": ["https://ag2.ai"], "format": "markdown", "links": True})
        assert search_result == ToolResult(TinyFishSearchResponse("q"))
        assert fetch_result == ToolResult(TinyFishFetchResponse())

    @pytest.mark.parametrize(
        ("name", "arguments", "missing"),
        [
            ("tinyfish_search", {"query": "q"}, "location"),
            ("tinyfish_fetch", {"urls": ["https://ag2.ai"]}, "fetch_format"),
        ],
    )
    async def test_missing_variable(
        self, respx_mock: MockRouter, name: str, arguments: dict[str, object], missing: str
    ) -> None:
        toolkit = TinyFishSearchToolkit(api_key="test-key", location=Variable(), format=Variable("fetch_format"))
        with pytest.raises(KeyError, match=missing):
            await invoke(toolkit, name, arguments)
        assert not respx_mock.calls.called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "method", "path", "arguments"),
    [
        ("tinyfish_search", "GET", "search", {"query": "q"}),
        ("tinyfish_fetch", "POST", "fetch", {"urls": ["https://ag2.ai"]}),
    ],
)
class TestClientErrors:
    async def test_custom_base_url_timeout_and_disabled_retries(
        self, respx_mock: MockRouter, name: str, method: str, path: str, arguments: dict[str, object]
    ) -> None:
        toolkit = TinyFishSearchToolkit(api_key="test-key", base_url="https://gateway.test", timeout=2.5, max_retries=0)
        route = respx_mock.route(method=method, url=f"https://gateway.test/v1/{path}").mock(
            side_effect=httpx.ReadTimeout
        )

        with pytest.raises(APITimeoutError) as error:
            await invoke(toolkit, name, arguments)

        request = _request(route)
        assert request.extensions["timeout"] == httpx.Timeout(2.5).as_dict()
        failed = error.value.request
        assert failed is not None
        assert (failed.method, failed.url, failed.content) == (method, request.url, request.content)
        assert isinstance(error.value.__cause__, httpx.ReadTimeout)

    async def test_authentication_error(
        self,
        toolkit: TinyFishSearchToolkit,
        respx_mock: MockRouter,
        name: str,
        method: str,
        path: str,
        arguments: dict[str, object],
    ) -> None:
        route = respx_mock.route(method=method, url=f"https://api.{path}.tinyfish.ai/").respond(
            401, json={"error": {"message": "Invalid key"}}
        )
        # AuthenticationError requires a keyword-only response and cannot be deep-copied by TrackingConfig.
        call = ToolCallEvent(name, arguments=json.dumps(arguments))
        agent = Agent("search", config=TestConfig(call, "done"), tools=[toolkit])

        with pytest.raises(AuthenticationError, match="Invalid key") as error:
            await agent.ask("search")

        _request(route)
        assert error.value.status_code == 401
        assert error.value.response is not None
        assert error.value.response.json() == {"error": {"message": "Invalid key"}}

    @pytest.mark.parametrize("body", ["", '{"results":'])
    async def test_invalid_json(
        self,
        toolkit: TinyFishSearchToolkit,
        respx_mock: MockRouter,
        name: str,
        method: str,
        path: str,
        arguments: dict[str, object],
        body: str,
    ) -> None:
        route = respx_mock.route(method=method, url=f"https://api.{path}.tinyfish.ai/").respond(text=body)
        with pytest.raises(json.JSONDecodeError):
            await invoke(toolkit, name, arguments)
        _request(route)


@pytest.mark.parametrize("previous", [None, "existing"])
def test_fetch_restores_integration_on_success_and_failure(previous: str | None) -> None:
    env = {"TINYFISH_API_KEY": "dummy-env-key"}
    if previous is not None:
        env["TF_API_INTEGRATION"] = previous
    run_module("test.extensions.tools.search._tinyfish_env", env=env)
