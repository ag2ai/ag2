# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from dirty_equals import IsPartialDict

pytest.importorskip("tavily")
pytest.importorskip("respx")

import httpx
import respx

from ag2 import Agent, Context, DataInput, Variable
from ag2.events import ToolCallEvent, ToolResultEvent
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import TavilySearchTool
from ag2.tools.search.tavily import IncludeRawContent, SearchResponse, SearchResult


@pytest.mark.asyncio
class TestSchema:
    async def test_default_schema(self, context: Context) -> None:
        [schema] = await TavilySearchTool(api_key="test").schemas(context)

        assert schema.function.name == "tavily_search"
        assert schema.function.parameters == IsPartialDict({
            "required": ["query"],
            "properties": {"query": IsPartialDict({"type": "string"})},
        })

    async def test_custom_schema(self, context: Context) -> None:
        tavily = TavilySearchTool(api_key="test", name="my_search", description="Custom search tool.")

        [schema] = await tavily.schemas(context)

        assert schema.function.name == "my_search"
        assert schema.function.description == "Custom search tool."
        assert schema.function.parameters == IsPartialDict({
            "required": ["query"],
            "properties": {"query": IsPartialDict({"type": "string"})},
        })


@pytest.mark.asyncio
class TestSearchExecution:
    @pytest.mark.parametrize(
        ("include_raw_content", "include_favicon"), [(None, None), (True, True), ("markdown", True), (False, False)]
    )
    async def test_structured_results_reach_the_agent(
        self, respx_mock: respx.MockRouter, include_raw_content: IncludeRawContent | None, include_favicon: bool | None
    ) -> None:
        route = respx_mock.post("https://api.tavily.com/search").respond(
            json={
                "query": "AG2 framework",
                "answer": "AG2 is an open-source multi-agent framework.",
                "results": [
                    {
                        "title": "AG2 Framework",
                        "url": "https://ag2.ai",
                        "content": "AG2 is an agent framework.",
                        "score": 0.95,
                        "raw_content": "# AG2\nFull text",
                        "favicon": "https://ag2.ai/favicon.ico",
                    },
                    {
                        "title": "GitHub - AG2",
                        "url": "https://github.com/ag2ai/ag2",
                        "content": "Open source repo.",
                        "score": 0.82,
                        "raw_content": None,
                        "favicon": None,
                    },
                ],
                "images": ["https://ag2.ai/img.png"],
            }
        )
        tavily = TavilySearchTool(
            api_key="test",
            include_raw_content=include_raw_content,
            include_favicon=include_favicon,
        )
        call = ToolCallEvent("tavily_search", arguments='{"query": "AG2 framework"}')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[tavily])

        await agent.ask("search")

        assert route.call_count == 1
        body = json.loads(route.calls.last.request.content)
        if include_raw_content is None:
            assert body == {"query": "AG2 framework"}
        else:
            assert body == {
                "query": "AG2 framework",
                "include_raw_content": include_raw_content,
                "include_favicon": include_favicon,
            }
        expected = SearchResponse(
            query="AG2 framework",
            results=[
                SearchResult(
                    title="AG2 Framework",
                    url="https://ag2.ai",
                    content="AG2 is an agent framework.",
                    score=0.95,
                    raw_content="# AG2\nFull text",
                    favicon="https://ag2.ai/favicon.ico",
                ),
                SearchResult(
                    title="GitHub - AG2",
                    url="https://github.com/ag2ai/ag2",
                    content="Open source repo.",
                    score=0.82,
                ),
            ],
            answer="AG2 is an open-source multi-agent framework.",
            images=["https://ag2.ai/img.png"],
        )
        assert ToolResultEvent.from_call(call, DataInput(expected)) in config.calls[-1].messages

    @pytest.mark.parametrize("response", [{"query": "nothing", "results": []}, {"results": None, "images": None}])
    async def test_search_empty_results(self, respx_mock: respx.MockRouter, response: dict[str, object]) -> None:
        respx_mock.post("https://api.tavily.com/search").respond(json=response)
        call = ToolCallEvent("tavily_search", arguments='{"query": "nothing"}')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[TavilySearchTool(api_key="test")])

        await agent.ask("search")

        expected = SearchResponse(query="nothing", results=[])
        assert ToolResultEvent.from_call(call, DataInput(expected)) in config.calls[-1].messages

    async def test_all_params_forwarded_to_client(self, respx_mock: respx.MockRouter) -> None:
        route = respx_mock.post("https://api.tavily.com/search").respond(json={"query": "q", "results": []})
        tavily = TavilySearchTool(
            api_key="test",
            max_results=3,
            search_depth="advanced",
            topic="news",
            include_answer=True,
            include_raw_content="markdown",
            include_images=True,
            time_range="week",
            start_date="2024-01-01",
            end_date="2024-12-31",
            days=7,
            include_domains=["arxiv.org"],
            exclude_domains=["medium.com"],
            country="US",
            auto_parameters=True,
            include_favicon=True,
        )
        call = ToolCallEvent("tavily_search", arguments='{"query": "q"}')
        agent = Agent("a", config=TestConfig(call, "done"), tools=[tavily])

        await agent.ask("search")

        assert json.loads(route.calls.last.request.content) == {
            "query": "q",
            "max_results": 3,
            "search_depth": "advanced",
            "topic": "news",
            "include_answer": True,
            "include_raw_content": "markdown",
            "include_images": True,
            "time_range": "week",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
            "days": 7,
            "include_domains": ["arxiv.org"],
            "exclude_domains": ["medium.com"],
            "country": "US",
            "auto_parameters": True,
            "include_favicon": True,
        }

    async def test_client_kwargs_forwarded_to_sdk(self, respx_mock: respx.MockRouter) -> None:
        custom_url = "https://custom.tavily.example"
        route = respx_mock.post(f"{custom_url}/search").respond(json={"query": "q", "results": []})
        tavily = TavilySearchTool(api_key="test", api_base_url=custom_url)
        call = ToolCallEvent("tavily_search", arguments='{"query": "q"}')
        agent = Agent("a", config=TestConfig(call, "done"), tools=[tavily])

        await agent.ask("search")

        assert json.loads(route.calls.last.request.content) == {"query": "q"}

    async def test_custom_tool_name_in_agent(self, respx_mock: respx.MockRouter) -> None:
        route = respx_mock.post("https://api.tavily.com/search").respond(json={"query": "AG2 framework", "results": []})
        tavily = TavilySearchTool(api_key="test", name="web_search")
        call = ToolCallEvent("web_search", arguments='{"query": "AG2 framework"}')
        agent = Agent("a", config=TestConfig(call, "done"), tools=[tavily])

        await agent.ask("search")

        assert json.loads(route.calls.last.request.content) == {"query": "AG2 framework"}

    async def test_network_failure_is_not_an_empty_search(self, respx_mock: respx.MockRouter) -> None:
        respx_mock.post("https://api.tavily.com/search").mock(side_effect=httpx.ConnectError("connection refused"))
        call = ToolCallEvent("tavily_search", arguments='{"query": "q"}')
        agent = Agent("a", config=TestConfig(call, "done"), tools=[TavilySearchTool(api_key="test")])

        with pytest.raises(httpx.ConnectError, match="connection refused"):
            await agent.ask("search")


@pytest.mark.asyncio
class TestTavilySearchToolVariable:
    async def test_resolved(self, respx_mock: respx.MockRouter) -> None:
        route = respx_mock.post("https://api.tavily.com/search").respond(json={"results": []})
        tavily = TavilySearchTool(api_key="test", search_depth=Variable("user_depth"), topic=Variable())
        call = ToolCallEvent("tavily_search", arguments='{"query": "test query"}')
        agent = Agent(
            "a",
            config=TestConfig(call, "done"),
            tools=[tavily],
            variables={"user_depth": "advanced", "topic": "news"},
        )

        await agent.ask("search")

        assert json.loads(route.calls.last.request.content) == {
            "query": "test query",
            "search_depth": "advanced",
            "topic": "news",
        }

    async def test_missing_raises(self, respx_mock: respx.MockRouter) -> None:
        tavily = TavilySearchTool(api_key="test", topic=Variable())
        call = ToolCallEvent("tavily_search", arguments='{"query": "test query"}')
        agent = Agent("a", config=TestConfig(call, "done"), tools=[tavily])

        with pytest.raises(KeyError, match="topic"):
            await agent.ask("search")

        assert not respx_mock.calls
