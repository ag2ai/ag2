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
from ag2.extensions.tools.search import XquikSearchToolkit
from ag2.extensions.tools.search.xquik import XquikTweetSearchResponse
from ag2.testing import TestConfig
from ag2.tools import ToolResult

from ._helpers import functions, invoke


@pytest.fixture
def toolkit() -> XquikSearchToolkit:
    return XquikSearchToolkit(api_key="test-key")


def _assert_request(
    route: Route, params: dict[str, str], *, base_url: str = "https://xquik.com", timeout: float = 60.0
) -> None:
    assert route.call_count == 1
    request = route.calls.last.request
    assert request.method == "GET"
    assert request.url.copy_with(query=None) == httpx.URL(f"{base_url}/api/v1/x/tweets/search")
    assert request.url.params == httpx.QueryParams(params)
    assert request.headers["x-api-key"] == "test-key"
    assert request.content == b""
    assert request.extensions["timeout"] == httpx.Timeout(timeout).as_dict()


def test_empty_api_key_raises_at_construction() -> None:
    with pytest.raises(ValueError, match="api_key is required"):
        XquikSearchToolkit(api_key="")


@pytest.mark.asyncio
class TestSchema:
    async def test_only_query_is_exposed(self, toolkit: XquikSearchToolkit, context: Context) -> None:
        [definition] = await functions(toolkit, context)

        assert definition.name == "xquik_tweet_search"
        assert definition.parameters == {
            "type": "object",
            "required": ["query"],
            "properties": {"query": IsPartialDict({"type": "string", "description": "The X search query string."})},
        }

    async def test_custom_tool_resolves_runtime_options(
        self, toolkit: XquikSearchToolkit, context: Context, respx_mock: MockRouter
    ) -> None:
        search = toolkit.search(
            name="search_x",
            description="Search X posts.",
            query_type=Variable(),
            cursor=Variable("page"),
            since_time=Variable(),
            until_time=Variable(default="2026-07-02T00:00:00Z"),
            limit=Variable("result_limit"),
        )
        [definition] = await functions(search, context)
        assert (definition.name, definition.description) == ("search_x", "Search X posts.")
        route = respx_mock.get().respond(json={"tweets": []})

        result = await invoke(
            search,
            "search_x",
            {"query": "AG2"},
            variables={
                "query_type": "Latest",
                "page": "c+/=",
                "since_time": "2026-07-01T00:00:00Z",
                "result_limit": 10,
            },
        )

        _assert_request(
            route,
            {
                "q": "AG2",
                "queryType": "Latest",
                "cursor": "c+/=",
                "sinceTime": "2026-07-01T00:00:00Z",
                "untilTime": "2026-07-02T00:00:00Z",
                "limit": "10",
            },
        )
        assert result == ToolResult(XquikTweetSearchResponse("AG2"))


@pytest.mark.asyncio
class TestTweetSearch:
    async def test_returns_tweets_and_pagination_without_unset_params(
        self, toolkit: XquikSearchToolkit, respx_mock: MockRouter
    ) -> None:
        query = "from:ag2ai AG2 & C++ #café"
        tweets: list[dict[str, object]] = [
            {"id": "123", "text": "AG2 release", "author": {"name": "AG2"}},
            {"id": "124", "text": "More"},
        ]
        route = respx_mock.get().respond(
            json={"tweets": tweets, "has_next_page": True, "next_cursor": "cursor-2", "count": 2}
        )

        result = await invoke(toolkit, "xquik_tweet_search", {"query": query})

        _assert_request(route, {"q": query})
        assert result == ToolResult(XquikTweetSearchResponse(query, tweets, has_next_page=True, next_cursor="cursor-2"))

    async def test_toolkit_defaults_and_custom_connection(self, respx_mock: MockRouter) -> None:
        toolkit = XquikSearchToolkit(
            api_key="test-key",
            base_url="https://gateway.example.com/xquik//",
            timeout=7.5,
            query_type="Top",
            cursor="cursor-1",
            since_time="2026-07-01T00:00:00Z",
            until_time="2026-07-02T00:00:00Z",
            limit=25,
        )
        route = respx_mock.get().respond(json={"tweets": []})

        result = await invoke(toolkit, "xquik_tweet_search", {"query": "AG2"})

        _assert_request(
            route,
            {
                "q": "AG2",
                "queryType": "Top",
                "cursor": "cursor-1",
                "sinceTime": "2026-07-01T00:00:00Z",
                "untilTime": "2026-07-02T00:00:00Z",
                "limit": "25",
            },
            base_url="https://gateway.example.com/xquik",
            timeout=7.5,
        )
        assert result == ToolResult(XquikTweetSearchResponse("AG2"))

    @pytest.mark.parametrize(
        "payload",
        [{}, {"tweets": [], "has_next_page": False}, {"tweets": {"id": "123"}, "has_next_page": 1, "next_cursor": 2}],
    )
    async def test_empty_or_malformed_fields(
        self, toolkit: XquikSearchToolkit, respx_mock: MockRouter, payload: dict[str, object]
    ) -> None:
        route = respx_mock.get().respond(json=payload)

        result = await invoke(toolkit, "xquik_tweet_search", {"query": "AG2"})

        _assert_request(route, {"q": "AG2"})
        assert result == ToolResult(XquikTweetSearchResponse("AG2"))


@pytest.mark.asyncio
class TestErrors:
    async def test_missing_variable_fails_before_request(
        self, toolkit: XquikSearchToolkit, respx_mock: MockRouter
    ) -> None:
        search = toolkit.search(limit=Variable("result_limit"))
        with pytest.raises(KeyError, match="result_limit"):
            await invoke(search, "xquik_tweet_search", {"query": "AG2"})
        assert not respx_mock.calls.called

    async def test_http_error_preserves_response(self, toolkit: XquikSearchToolkit, respx_mock: MockRouter) -> None:
        route = respx_mock.get().respond(429, json={"detail": "Rate limit exceeded"})
        # TrackingConfig cannot deepcopy HTTPStatusError's keyword-only request and response.
        call = ToolCallEvent("xquik_tweet_search", arguments='{"query":"AG2"}')
        agent = Agent("search", config=TestConfig(call, "done"), tools=[toolkit])

        with pytest.raises(httpx.HTTPStatusError) as error:
            await agent.ask("search")

        _assert_request(route, {"q": "AG2"})
        assert error.value.response.status_code == 429
        assert error.value.response.json() == {"detail": "Rate limit exceeded"}

    @pytest.mark.parametrize("body", ["", '{"tweets":'])
    async def test_invalid_json(self, toolkit: XquikSearchToolkit, respx_mock: MockRouter, body: str) -> None:
        route = respx_mock.get().respond(text=body)
        with pytest.raises(json.JSONDecodeError):
            await invoke(toolkit, "xquik_tweet_search", {"query": "AG2"})
        _assert_request(route, {"q": "AG2"})

    async def test_read_timeout_is_not_retried(self, toolkit: XquikSearchToolkit, respx_mock: MockRouter) -> None:
        route = respx_mock.get().mock(side_effect=httpx.ReadTimeout("read timed out"))
        with pytest.raises(httpx.ReadTimeout, match="read timed out"):
            await invoke(toolkit, "xquik_tweet_search", {"query": "AG2"})
        _assert_request(route, {"q": "AG2"})
