# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import httpx
import pytest
from dirty_equals import IsPartialDict

pytest.importorskip("exa_py")
pytest.importorskip("respx")

from respx import MockRouter

from ag2 import Context, Variable
from ag2.extensions.tools.search import ExaToolkit
from ag2.extensions.tools.search.exa import (
    ExaAnswerCitation,
    ExaAnswerResult,
    ExaContentResult,
    ExaSearchResponse,
    ExaSearchResult,
)
from ag2.tools import ToolResult, Toolkit

from ._helpers import functions, invoke


@pytest.fixture
def toolkit() -> ExaToolkit:
    return ExaToolkit(api_key="test-exa-key")


def _assert_post(router: MockRouter, path: str, body: dict[str, object]) -> None:
    assert router.calls.call_count == 1
    request = router.calls.last.request
    assert request.method == "POST"
    assert request.url == httpx.URL(f"https://api.exa.ai/{path}")
    assert dict(request.headers) == IsPartialDict({
        "content-type": "application/json",
        "x-api-key": "test-exa-key",
        "x-exa-integration": "ag2",
    })
    assert json.loads(request.content) == body


@pytest.mark.asyncio
class TestSchema:
    async def test_default_tools(self, toolkit: ExaToolkit, context: Context) -> None:
        definitions = await functions(toolkit, context)

        assert [definition.name for definition in definitions] == [
            "exa_search",
            "exa_find_similar",
            "exa_get_contents",
            "exa_answer",
        ]
        string = IsPartialDict({"type": "string"})
        urls = IsPartialDict({"type": "array", "items": {"type": "string"}})
        assert [definition.parameters for definition in definitions] == [
            {"type": "object", "required": ["query"], "properties": {"query": string}},
            {"type": "object", "required": ["url"], "properties": {"url": string}},
            {"type": "object", "required": ["urls"], "properties": {"urls": urls}},
            {"type": "object", "required": ["query"], "properties": {"query": string}},
        ]

    async def test_selected_tools_with_custom_search(
        self, toolkit: ExaToolkit, context: Context, respx_mock: MockRouter
    ) -> None:
        selected = Toolkit(toolkit.search(name="neural_search", description="Custom neural search."), toolkit.answer())
        search, answer = await functions(selected, context)
        assert (search.name, search.description, answer.name) == (
            "neural_search",
            "Custom neural search.",
            "exa_answer",
        )
        respx_mock.post().respond(json={"results": []})

        result = await invoke(selected, "neural_search", {"query": "nothing"})

        _assert_post(respx_mock, "search", {"query": "nothing", "contents": {"text": {"maxCharacters": 10_000}}})
        assert result == ToolResult(ExaSearchResponse(query="nothing"))


@pytest.mark.asyncio
class TestSearch:
    async def test_ranked_results(self, toolkit: ExaToolkit, respx_mock: MockRouter) -> None:
        respx_mock.post().respond(
            json={
                "results": [
                    {
                        "title": "AG2 Framework",
                        "url": "https://ag2.ai",
                        "score": 0.95,
                        "publishedDate": "2024-01-01",
                        "author": "ag2ai",
                    },
                    {"url": "https://github.com/ag2ai/ag2", "title": None, "score": 0.82},
                ],
            }
        )

        result = await invoke(toolkit, "exa_search", {"query": "AG2 framework"})

        _assert_post(respx_mock, "search", {"query": "AG2 framework", "contents": {"text": {"maxCharacters": 10_000}}})
        assert result == ToolResult(
            ExaSearchResponse(
                query="AG2 framework",
                results=[
                    ExaSearchResult(
                        title="AG2 Framework",
                        url="https://ag2.ai",
                        score=0.95,
                        published_date="2024-01-01",
                        author="ag2ai",
                    ),
                    ExaSearchResult(title="", url="https://github.com/ag2ai/ag2", score=0.82),
                ],
            )
        )

    async def test_toolkit_defaults(self, respx_mock: MockRouter) -> None:
        toolkit = ExaToolkit(api_key="test-exa-key", num_results=7, max_characters=800)
        respx_mock.post().respond(json={"results": []})

        result = await invoke(toolkit, "exa_search", {"query": "q"})

        _assert_post(
            respx_mock, "search", {"query": "q", "numResults": 7, "contents": {"text": {"maxCharacters": 800}}}
        )
        assert result == ToolResult(ExaSearchResponse(query="q"))

    async def test_individual_tool_filters_and_text(self, toolkit: ExaToolkit, respx_mock: MockRouter) -> None:
        search = toolkit.search(
            num_results=7,
            search_type="neural",
            category="research paper",
            include_domains=["arxiv.org"],
            exclude_domains=["medium.com"],
            start_published_date="2024-01-01",
            end_published_date="2024-12-31",
            start_crawl_date="2025-01-01",
            end_crawl_date="2025-02-01",
            max_characters=500,
            livecrawl="always",
        )
        respx_mock.post().respond(
            json={
                "results": [{"title": "Paper", "url": "https://arxiv.org/paper", "text": "full article text"}],
            }
        )

        result = await invoke(search, "exa_search", {"query": "agents"})

        _assert_post(
            respx_mock,
            "search",
            {
                "query": "agents",
                "numResults": 7,
                "type": "neural",
                "category": "research paper",
                "includeDomains": ["arxiv.org"],
                "excludeDomains": ["medium.com"],
                "startPublishedDate": "2024-01-01",
                "endPublishedDate": "2024-12-31",
                "startCrawlDate": "2025-01-01",
                "endCrawlDate": "2025-02-01",
                "contents": {"text": {"maxCharacters": 500}, "livecrawl": "always"},
            },
        )
        assert result == ToolResult(
            ExaSearchResponse(
                query="agents",
                results=[ExaSearchResult(title="Paper", url="https://arxiv.org/paper", text="full article text")],
            )
        )

    async def test_resolves_named_and_implicit_variables(self, toolkit: ExaToolkit, respx_mock: MockRouter) -> None:
        search = toolkit.search(num_results=Variable("user_limit"), search_type=Variable(), livecrawl=Variable())
        respx_mock.post().respond(json={"results": []})

        result = await invoke(
            search,
            "exa_search",
            {"query": "q"},
            variables={"user_limit": 10, "search_type": "neural", "livecrawl": "fallback"},
        )

        _assert_post(
            respx_mock,
            "search",
            {
                "query": "q",
                "numResults": 10,
                "type": "neural",
                "contents": {"livecrawl": "fallback"},
            },
        )
        assert result == ToolResult(ExaSearchResponse(query="q"))

    async def test_missing_variable_fails_before_request(self, toolkit: ExaToolkit, respx_mock: MockRouter) -> None:
        with pytest.raises(KeyError, match="search_type"):
            await invoke(toolkit.search(search_type=Variable()), "exa_search", {"query": "q"})

        assert not respx_mock.calls


@pytest.mark.asyncio
class TestFindSimilar:
    async def test_toolkit_result_limit(self, respx_mock: MockRouter) -> None:
        toolkit = ExaToolkit(api_key="test-exa-key", num_results=4, max_characters=800)
        respx_mock.post().respond(json={"results": []})

        result = await invoke(toolkit, "exa_find_similar", {"url": "https://ag2.ai"})

        _assert_post(
            respx_mock,
            "findSimilar",
            {
                "url": "https://ag2.ai",
                "numResults": 4,
                "contents": {"text": {"maxCharacters": 10_000}},
            },
        )
        assert result == ToolResult([])

    @pytest.mark.parametrize("exclude_source", [True, False])
    async def test_domain_filters(self, toolkit: ExaToolkit, respx_mock: MockRouter, exclude_source: bool) -> None:
        similar = toolkit.find_similar(
            num_results=3,
            include_domains=["example.org"],
            exclude_domains=["example.net"],
            exclude_source_domain=Variable(),
        )
        respx_mock.post().respond(
            json={
                "results": [
                    {
                        "title": "Similar page",
                        "url": "https://example.org",
                        "score": 0.9,
                        "author": "Ada",
                        "publishedDate": "2025-01-02",
                        "text": "An example",
                    }
                ],
            }
        )

        result = await invoke(
            similar, "exa_find_similar", {"url": "https://ag2.ai"}, variables={"exclude_source_domain": exclude_source}
        )

        _assert_post(
            respx_mock,
            "findSimilar",
            {
                "url": "https://ag2.ai",
                "numResults": 3,
                "includeDomains": ["example.org"],
                "excludeDomains": ["example.net"],
                "excludeSourceDomain": exclude_source,
                "contents": {"text": {"maxCharacters": 10_000}},
            },
        )
        assert result == ToolResult([
            ExaSearchResult(
                title="Similar page",
                url="https://example.org",
                score=0.9,
                author="Ada",
                published_date="2025-01-02",
                text="An example",
            )
        ])


@pytest.mark.asyncio
class TestGetContents:
    async def test_pages_with_and_without_text(self, toolkit: ExaToolkit, respx_mock: MockRouter) -> None:
        urls = ["https://ag2.ai", "https://example.org"]
        respx_mock.post().respond(
            json={
                "results": [
                    {
                        "url": urls[0],
                        "title": "AG2",
                        "text": "full text",
                        "author": "ag2ai",
                        "publishedDate": "2024-01-01",
                    },
                    {"url": urls[1]},
                ],
            }
        )

        result = await invoke(toolkit, "exa_get_contents", {"urls": urls})

        _assert_post(respx_mock, "contents", {"urls": urls, "text": True})
        assert result == ToolResult([
            ExaContentResult(url=urls[0], title="AG2", text="full text", author="ag2ai", published_date="2024-01-01"),
            ExaContentResult(url=urls[1], title="", text=""),
        ])

    async def test_no_pages_returned(self, toolkit: ExaToolkit, respx_mock: MockRouter) -> None:
        respx_mock.post().respond(json={"results": []})

        result = await invoke(toolkit, "exa_get_contents", {"urls": ["https://ag2.ai"]})

        _assert_post(respx_mock, "contents", {"urls": ["https://ag2.ai"], "text": True})
        assert result == ToolResult([])


@pytest.mark.asyncio
class TestAnswer:
    async def test_citations(self, toolkit: ExaToolkit, respx_mock: MockRouter) -> None:
        respx_mock.post().respond(
            json={
                "answer": "AG2 is an open-source multi-agent framework.",
                "citations": [
                    {"url": "https://ag2.ai", "title": "AG2", "text": "About AG2"},
                    {"url": "https://github.com/ag2ai/ag2", "title": "GitHub", "text": "Source code"},
                    {"url": "https://example.org"},
                ],
            }
        )

        result = await invoke(toolkit, "exa_answer", {"query": "What is AG2?"})

        _assert_post(respx_mock, "answer", {"query": "What is AG2?", "text": True, "stream": False})
        assert result == ToolResult(
            ExaAnswerResult(
                answer="AG2 is an open-source multi-agent framework.",
                citations=[
                    ExaAnswerCitation(url="https://ag2.ai", title="AG2", text="About AG2"),
                    ExaAnswerCitation(url="https://github.com/ag2ai/ag2", title="GitHub", text="Source code"),
                    ExaAnswerCitation(url="https://example.org", title="", text=""),
                ],
            )
        )

    async def test_no_citations(self, toolkit: ExaToolkit, respx_mock: MockRouter) -> None:
        respx_mock.post().respond(json={"answer": "Unknown", "citations": []})

        result = await invoke(toolkit, "exa_answer", {"query": "Who?"})

        _assert_post(respx_mock, "answer", {"query": "Who?", "text": True, "stream": False})
        assert result == ToolResult(ExaAnswerResult(answer="Unknown"))

    async def test_structured_answer_is_an_error(self, toolkit: ExaToolkit, respx_mock: MockRouter) -> None:
        respx_mock.post().respond(json={"answer": {"name": "AG2"}, "citations": []})

        with pytest.raises(TypeError, match="without a text answer"):
            await invoke(toolkit, "exa_answer", {"query": "What is AG2?"})

        _assert_post(respx_mock, "answer", {"query": "What is AG2?", "text": True, "stream": False})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "path", "arguments"),
    [
        ("exa_search", "search", {"query": "agents"}),
        ("exa_find_similar", "findSimilar", {"url": "https://ag2.ai"}),
        ("exa_get_contents", "contents", {"urls": ["https://ag2.ai"]}),
        ("exa_answer", "answer", {"query": "What is AG2?"}),
    ],
)
class TestRequestErrors:
    async def test_http_error(
        self, toolkit: ExaToolkit, respx_mock: MockRouter, name: str, path: str, arguments: dict[str, object]
    ) -> None:
        respx_mock.post(f"https://api.exa.ai/{path}").respond(429, json={"error": "rate limit"})

        with pytest.raises(ValueError, match="429.*rate limit"):
            await invoke(toolkit, name, arguments)

    async def test_malformed_json(
        self, toolkit: ExaToolkit, respx_mock: MockRouter, name: str, path: str, arguments: dict[str, object]
    ) -> None:
        route = respx_mock.post(f"https://api.exa.ai/{path}").respond(text="not JSON")

        with pytest.raises(ValueError):
            await invoke(toolkit, name, arguments)

        assert route.call_count == 1

    async def test_timeout(
        self, toolkit: ExaToolkit, respx_mock: MockRouter, name: str, path: str, arguments: dict[str, object]
    ) -> None:
        respx_mock.post(f"https://api.exa.ai/{path}").side_effect = httpx.ReadTimeout("Exa timed out")

        with pytest.raises(httpx.ReadTimeout, match="Exa timed out"):
            await invoke(toolkit, name, arguments)
