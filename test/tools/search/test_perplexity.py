# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from dirty_equals import IsPartialDict

pytest.importorskip("perplexity")
pytest.importorskip("respx")

import respx
from perplexity import BadRequestError

from ag2 import Agent, Context, DataInput, ImageInput, Variable, __version__
from ag2.events import ToolCallEvent, ToolResultEvent
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import PerplexitySearchToolkit, ToolResult
from ag2.tools.final import FunctionToolSchema
from ag2.tools.search.perplexity import PerplexityImageMeta, PerplexitySearchResponse, PerplexitySearchResult


def _chat_response(content: str = "") -> dict[str, object]:
    return {
        "id": "chatcmpl-xxx",
        "model": "sonar",
        "created": 1700000000,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
    }


@pytest.mark.asyncio
class TestSchema:
    async def test_default_tools_require_only_a_string_query(self, context: Context) -> None:
        toolkit = PerplexitySearchToolkit(api_key="test")

        schemas = await toolkit.schemas(context)

        names = []
        for schema in schemas:
            assert isinstance(schema, FunctionToolSchema)
            names.append(schema.function.name)
            assert schema.function.parameters == IsPartialDict({
                "required": ["query"],
                "properties": {"query": IsPartialDict({"type": "string"})},
            })
        assert names == ["perplexity_search", "perplexity_answer"]

    async def test_custom_search_name_and_description(self, context: Context) -> None:
        toolkit = PerplexitySearchToolkit(api_key="test")
        custom = toolkit.search(name="web_search", description="Custom search.")

        [schema] = await custom.schemas(context)

        assert schema.function.name == "web_search"
        assert schema.function.description == "Custom search."

    async def test_custom_answer_name_and_description(self, context: Context) -> None:
        toolkit = PerplexitySearchToolkit(api_key="test")
        custom = toolkit.answer(name="ask_perplexity", description="Custom answer.")

        [schema] = await custom.schemas(context)

        assert schema.function.name == "ask_perplexity"
        assert schema.function.description == "Custom answer."


@pytest.mark.asyncio
class TestToolkit:
    async def test_search_and_answer_return_structured_results(self, respx_mock: respx.MockRouter) -> None:
        results: list[dict[str, str | None]] = [
            {
                "title": "AG2 Framework",
                "url": "https://ag2.ai",
                "snippet": "AG2 is an agent framework.",
                "date": "2026-01-01",
            },
            {
                "title": "GitHub - AG2",
                "url": "https://github.com/ag2ai/ag2",
                "snippet": "Open source repo.",
                "date": None,
            },
        ]
        respx_mock.post("https://api.perplexity.ai/search", json={"query": "AG2 framework"}).respond(
            json={"id": "search-xxx", "results": results}
        )
        respx_mock.post("https://api.perplexity.ai/chat/completions").respond(
            json={
                **_chat_response("AG2 is an open-source multi-agent framework."),
                "search_results": results,
                "citations": ["https://ag2.ai", "https://github.com/ag2ai/ag2"],
            }
        )
        search = ToolCallEvent("perplexity_search", arguments='{"query": "AG2 framework"}')
        answer = ToolCallEvent("perplexity_answer", arguments='{"query": "What is AG2?"}')
        config = TrackingConfig(TestConfig(search, answer, "done"))
        agent = Agent("a", config=config, tools=[PerplexitySearchToolkit(api_key="test")])

        await agent.ask("search and answer")

        expected = [
            PerplexitySearchResult(
                title="AG2 Framework",
                url="https://ag2.ai",
                snippet="AG2 is an agent framework.",
                date="2026-01-01",
            ),
            PerplexitySearchResult(
                title="GitHub - AG2",
                url="https://github.com/ag2ai/ag2",
                snippet="Open source repo.",
                date=None,
            ),
        ]
        _, after_search, after_answer = config.calls
        search_response = PerplexitySearchResponse(query="AG2 framework", results=expected)
        assert ToolResultEvent.from_call(search, DataInput(search_response)) in after_search.messages
        answer_response = PerplexitySearchResponse(
            query="What is AG2?",
            results=expected,
            content="AG2 is an open-source multi-agent framework.",
            citations=["https://ag2.ai", "https://github.com/ag2ai/ag2"],
        )
        assert ToolResultEvent.from_call(answer, DataInput(answer_response)) in after_answer.messages

    async def test_client_options_apply_to_both_endpoints(self, respx_mock: respx.MockRouter) -> None:
        custom_url = "https://custom.perplexity.example"
        search = respx_mock.post(f"{custom_url}/search").respond(json={"id": "search-xxx", "results": []})
        answer = respx_mock.post(f"{custom_url}/chat/completions").respond(json=_chat_response())
        toolkit = PerplexitySearchToolkit(
            api_key="test",
            base_url=custom_url,
            default_headers={"X-Trace-Id": "abc-123"},
        )
        config = TestConfig(
            ToolCallEvent("perplexity_search", arguments='{"query": "q"}'),
            ToolCallEvent("perplexity_answer", arguments='{"query": "q"}'),
            "done",
        )
        agent = Agent("a", config=config, tools=[toolkit])

        await agent.ask("search and answer")

        for route in (search, answer):
            assert route.call_count == 1
            headers = route.calls.last.request.headers
            assert headers["X-Pplx-Integration"] == f"ag2/{__version__}"
            assert headers["X-Trace-Id"] == "abc-123"

    @pytest.mark.parametrize(
        ("name", "path"), [("perplexity_search", "search"), ("perplexity_answer", "chat/completions")]
    )
    async def test_provider_rejection_is_not_an_empty_result(
        self, respx_mock: respx.MockRouter, name: str, path: str
    ) -> None:
        respx_mock.post(f"https://api.perplexity.ai/{path}").respond(400, json={"error": {"message": "invalid query"}})
        call = ToolCallEvent(name, arguments='{"query": "q"}')
        agent = Agent("a", config=TestConfig(call, "done"), tools=[PerplexitySearchToolkit(api_key="test")])

        with pytest.raises(BadRequestError, match="invalid query"):
            await agent.ask("search")


@pytest.mark.asyncio
class TestSearch:
    @pytest.mark.parametrize("standalone", [False, True])
    async def test_empty_results_and_default_request(self, respx_mock: respx.MockRouter, standalone: bool) -> None:
        route = respx_mock.post("https://api.perplexity.ai/search").respond(json={"id": "search-xxx", "results": []})
        toolkit = PerplexitySearchToolkit(api_key="test")
        call = ToolCallEvent("perplexity_search", arguments='{"query": "nothing"}')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[toolkit.search() if standalone else toolkit])

        await agent.ask("search")

        assert json.loads(route.calls.last.request.content) == {"query": "nothing"}
        expected = PerplexitySearchResponse(query="nothing", results=[])
        assert ToolResultEvent.from_call(call, DataInput(expected)) in config.calls[-1].messages
        if standalone:
            [schema] = config.calls[0].tools
            assert isinstance(schema, FunctionToolSchema)
            assert schema.function.name == "perplexity_search"

    async def test_all_params_forwarded(self, respx_mock: respx.MockRouter) -> None:
        route = respx_mock.post("https://api.perplexity.ai/search").respond(json={"id": "search-xxx", "results": []})
        toolkit = PerplexitySearchToolkit(api_key="test")
        search_tool = toolkit.search(
            max_results=5,
            max_tokens_per_page=512,
            search_domain_filter=["arxiv.org", "-medium.com"],
            search_recency_filter="week",
            search_after_date_filter="1/1/2025",
            search_before_date_filter="12/31/2025",
        )
        call = ToolCallEvent("perplexity_search", arguments='{"query": "q"}')
        agent = Agent("a", config=TestConfig(call, "done"), tools=[search_tool])

        await agent.ask("search")

        assert json.loads(route.calls.last.request.content) == {
            "query": "q",
            "max_results": 5,
            "max_tokens_per_page": 512,
            "search_domain_filter": ["arxiv.org", "-medium.com"],
            "search_recency_filter": "week",
            "search_after_date_filter": "1/1/2025",
            "search_before_date_filter": "12/31/2025",
        }

    async def test_custom_tool_name_in_agent(self, respx_mock: respx.MockRouter) -> None:
        route = respx_mock.post("https://api.perplexity.ai/search").respond(json={"id": "search-xxx", "results": []})
        toolkit = PerplexitySearchToolkit(api_key="test")
        call = ToolCallEvent("web_search", arguments='{"query": "q"}')
        agent = Agent("a", config=TestConfig(call, "done"), tools=[toolkit.search(name="web_search")])

        await agent.ask("search")

        assert json.loads(route.calls.last.request.content) == {"query": "q"}

    async def test_variables_resolved(self, respx_mock: respx.MockRouter) -> None:
        route = respx_mock.post("https://api.perplexity.ai/search").respond(json={"id": "search-xxx", "results": []})
        toolkit = PerplexitySearchToolkit(api_key="test")
        search_tool = toolkit.search(max_results=Variable("user_max"), search_recency_filter=Variable())
        call = ToolCallEvent("perplexity_search", arguments='{"query": "test query"}')
        agent = Agent(
            "a",
            config=TestConfig(call, "done"),
            tools=[search_tool],
            variables={"user_max": 7, "search_recency_filter": "day"},
        )

        await agent.ask("search")

        assert json.loads(route.calls.last.request.content) == {
            "query": "test query",
            "max_results": 7,
            "search_recency_filter": "day",
        }

    async def test_missing_variable_prevents_search(self, respx_mock: respx.MockRouter) -> None:
        toolkit = PerplexitySearchToolkit(api_key="test")
        search_tool = toolkit.search(max_results=Variable())
        call = ToolCallEvent("perplexity_search", arguments='{"query": "test query"}')
        agent = Agent("a", config=TestConfig(call, "done"), tools=[search_tool])

        with pytest.raises(KeyError, match="max_results"):
            await agent.ask("search")

        assert not respx_mock.calls


@pytest.mark.asyncio
class TestAnswer:
    @pytest.mark.parametrize("standalone", [False, True])
    async def test_empty_results_and_default_request(self, respx_mock: respx.MockRouter, standalone: bool) -> None:
        route = respx_mock.post("https://api.perplexity.ai/chat/completions").respond(json=_chat_response())
        toolkit = PerplexitySearchToolkit(api_key="test")
        call = ToolCallEvent("perplexity_answer", arguments='{"query": "nothing"}')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[toolkit.answer() if standalone else toolkit])

        await agent.ask("answer")

        assert json.loads(route.calls.last.request.content) == {
            "model": "sonar",
            "messages": [
                {"role": "system", "content": "Be precise and concise."},
                {"role": "user", "content": "nothing"},
            ],
            "max_tokens": 1000,
            "web_search_options": {"search_context_size": "high"},
        }
        expected = PerplexitySearchResponse(query="nothing", results=[], content="", citations=[])
        assert ToolResultEvent.from_call(call, DataInput(expected)) in config.calls[-1].messages
        if standalone:
            [schema] = config.calls[0].tools
            assert isinstance(schema, FunctionToolSchema)
            assert schema.function.name == "perplexity_answer"

    async def test_no_choices_preserves_citations_without_answer_text(self, respx_mock: respx.MockRouter) -> None:
        respx_mock.post("https://api.perplexity.ai/chat/completions").respond(
            json={**_chat_response(), "choices": [], "citations": ["https://ag2.ai"]}
        )
        call = ToolCallEvent("perplexity_answer", arguments='{"query": "AG2"}')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[PerplexitySearchToolkit(api_key="test")])

        await agent.ask("answer")

        expected = PerplexitySearchResponse(query="AG2", content=None, citations=["https://ag2.ai"])
        assert ToolResultEvent.from_call(call, DataInput(expected)) in config.calls[-1].messages

    @pytest.mark.parametrize("return_images", [True, False])
    async def test_all_params_forwarded(self, respx_mock: respx.MockRouter, return_images: bool) -> None:
        route = respx_mock.post("https://api.perplexity.ai/chat/completions").respond(json=_chat_response())
        toolkit = PerplexitySearchToolkit(api_key="test")
        answer_tool = toolkit.answer(
            model="sonar-pro",
            max_tokens=2000,
            search_domain_filter=["arxiv.org", "-medium.com"],
            search_context_size="medium",
            search_mode="academic",
            search_recency_filter="week",
            return_images=return_images,
            return_related_questions=True,
        )
        call = ToolCallEvent("perplexity_answer", arguments='{"query": "q"}')
        agent = Agent("a", config=TestConfig(call, "done"), tools=[answer_tool])

        await agent.ask("answer")

        assert json.loads(route.calls.last.request.content) == {
            "model": "sonar-pro",
            "messages": [
                {"role": "system", "content": "Be precise and concise."},
                {"role": "user", "content": "q"},
            ],
            "max_tokens": 2000,
            "web_search_options": {"search_context_size": "medium"},
            "search_domain_filter": ["arxiv.org", "-medium.com"],
            "search_mode": "academic",
            "search_recency_filter": "week",
            "return_images": return_images,
            "return_related_questions": True,
        }

    async def test_custom_tool_name_in_agent(self, respx_mock: respx.MockRouter) -> None:
        route = respx_mock.post("https://api.perplexity.ai/chat/completions").respond(json=_chat_response())
        toolkit = PerplexitySearchToolkit(api_key="test")
        call = ToolCallEvent("ask_perplexity", arguments='{"query": "q"}')
        agent = Agent("a", config=TestConfig(call, "done"), tools=[toolkit.answer(name="ask_perplexity")])

        await agent.ask("answer")

        assert route.call_count == 1

    async def test_returns_image_parts_when_api_yields_images(self, respx_mock: respx.MockRouter) -> None:
        respx_mock.post("https://api.perplexity.ai/chat/completions").respond(
            json={
                **_chat_response("See attached images."),
                "images": [
                    {
                        "image_url": "https://example.com/a.jpg",
                        "origin_url": "https://example.com/a",
                        "title": "Image A",
                        "width": 800,
                        "height": 600,
                    },
                    {
                        "image_url": "https://example.com/b.png",
                        "origin_url": "https://example.com/b",
                        "title": "Image B",
                        "width": 1024,
                        "height": 768,
                    },
                ],
            }
        )
        toolkit = PerplexitySearchToolkit(api_key="test")
        call = ToolCallEvent("perplexity_answer", arguments='{"query": "show me images"}')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[toolkit.answer(return_images=True)])

        await agent.ask("answer")

        response = PerplexitySearchResponse(
            query="show me images",
            results=[],
            content="See attached images.",
            citations=[],
            images=[
                PerplexityImageMeta(
                    image_url="https://example.com/a.jpg",
                    origin_url="https://example.com/a",
                    title="Image A",
                    width=800,
                    height=600,
                ),
                PerplexityImageMeta(
                    image_url="https://example.com/b.png",
                    origin_url="https://example.com/b",
                    title="Image B",
                    width=1024,
                    height=768,
                ),
            ],
        )
        expected = ToolResult(
            DataInput(response),
            ImageInput(url="https://example.com/a.jpg"),
            ImageInput(url="https://example.com/b.png"),
        )
        assert ToolResultEvent.from_call(call, expected) in config.calls[-1].messages

    async def test_skips_image_entries_without_image_url(self, respx_mock: respx.MockRouter) -> None:
        respx_mock.post("https://api.perplexity.ai/chat/completions").respond(
            json={
                **_chat_response(),
                "images": [
                    {"origin_url": None, "title": None, "width": None, "height": None},
                    {"image_url": ""},
                    {"image_url": "https://example.com/ok.jpg"},
                ],
            }
        )
        toolkit = PerplexitySearchToolkit(api_key="test")
        call = ToolCallEvent("perplexity_answer", arguments='{"query": "q"}')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[toolkit.answer(return_images=True)])

        await agent.ask("answer")

        response = PerplexitySearchResponse(
            query="q", content="", images=[PerplexityImageMeta(image_url="https://example.com/ok.jpg")]
        )
        expected = ToolResult(DataInput(response), ImageInput(url="https://example.com/ok.jpg"))
        assert ToolResultEvent.from_call(call, expected) in config.calls[-1].messages

    async def test_variables_resolved(self, respx_mock: respx.MockRouter) -> None:
        route = respx_mock.post("https://api.perplexity.ai/chat/completions").respond(json=_chat_response())
        toolkit = PerplexitySearchToolkit(api_key="test")
        answer_tool = toolkit.answer(model=Variable("user_model"), search_recency_filter=Variable())
        call = ToolCallEvent("perplexity_answer", arguments='{"query": "test query"}')
        agent = Agent(
            "a",
            config=TestConfig(call, "done"),
            tools=[answer_tool],
            variables={"user_model": "sonar-pro", "search_recency_filter": "day"},
        )

        await agent.ask("answer")

        assert json.loads(route.calls.last.request.content) == {
            "model": "sonar-pro",
            "messages": [
                {"role": "system", "content": "Be precise and concise."},
                {"role": "user", "content": "test query"},
            ],
            "max_tokens": 1000,
            "web_search_options": {"search_context_size": "high"},
            "search_recency_filter": "day",
        }

    async def test_missing_variable_prevents_answer(self, respx_mock: respx.MockRouter) -> None:
        toolkit = PerplexitySearchToolkit(api_key="test")
        answer_tool = toolkit.answer(search_mode=Variable())
        call = ToolCallEvent("perplexity_answer", arguments='{"query": "test query"}')
        agent = Agent("a", config=TestConfig(call, "done"), tools=[answer_tool])

        with pytest.raises(KeyError, match="search_mode"):
            await agent.ask("answer")

        assert not respx_mock.calls
