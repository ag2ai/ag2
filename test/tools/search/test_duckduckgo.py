# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from dirty_equals import IsPartialDict
from pydantic import ValidationError

pytest.importorskip("ddgs")

from ddgs.ddgs import DDGS

from ag2 import Agent, Context, DataInput, Variable
from ag2.events import ToolCallEvent, ToolResultEvent
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import DuckDuckSearchTool
from ag2.tools.search.duckduckgo import SearchResponse, SearchResult


class RecordingDDGS(DDGS):
    def __init__(self, *results: dict[str, str]) -> None:
        super().__init__()
        self.results = list(results)
        self.calls: list[dict[str, object]] = []

    def text(self, query: str, **kwargs: object) -> list[dict[str, str]]:
        self.calls.append({"query": query, **kwargs})
        return self.results


@pytest.mark.asyncio
class TestSchema:
    async def test_default_schema(self, context: Context) -> None:
        [schema] = await DuckDuckSearchTool().schemas(context)

        assert schema.function.name == "duckduckgo_search"
        assert schema.function.parameters == IsPartialDict({
            "properties": {"query": IsPartialDict({"type": "string"})},
            "required": ["query"],
        })

    async def test_custom_schema(self, context: Context) -> None:
        ddg = DuckDuckSearchTool(name="my_search", description="Custom search tool.")

        [schema] = await ddg.schemas(context)

        assert schema.function.name == "my_search"
        assert schema.function.description == "Custom search tool."
        assert schema.function.parameters == IsPartialDict({
            "properties": {"query": IsPartialDict({"type": "string"})},
            "required": ["query"],
        })


@pytest.mark.asyncio
class TestSearchExecution:
    async def test_search_returns_structured_results(self) -> None:
        client = RecordingDDGS(
            {"title": "AG2 Framework", "href": "https://ag2.ai", "body": "AG2 is an agent framework."},
            {"title": "GitHub - AG2", "href": "https://github.com/ag2ai/ag2", "body": "Open source repo."},
        )
        call = ToolCallEvent("duckduckgo_search", arguments='{"query": "AG2 framework"}')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[DuckDuckSearchTool(client=client)])

        await agent.ask("search")

        assert client.calls == [
            {"query": "AG2 framework", "region": "us-en", "safesearch": "moderate", "max_results": 5}
        ]
        expected = SearchResponse(
            query="AG2 framework",
            results=[
                SearchResult(title="AG2 Framework", href="https://ag2.ai", body="AG2 is an agent framework."),
                SearchResult(title="GitHub - AG2", href="https://github.com/ag2ai/ag2", body="Open source repo."),
            ],
        )
        assert ToolResultEvent.from_call(call, DataInput(expected)) in config.calls[-1].messages

    async def test_search_empty_results(self) -> None:
        call = ToolCallEvent("duckduckgo_search", arguments='{"query": "nonexistent query"}')
        config = TrackingConfig(TestConfig(call, "done"))
        agent = Agent("a", config=config, tools=[DuckDuckSearchTool(client=RecordingDDGS())])

        await agent.ask("search")

        expected = SearchResponse(query="nonexistent query", results=[])
        assert ToolResultEvent.from_call(call, DataInput(expected)) in config.calls[-1].messages

    async def test_custom_client_used(self) -> None:
        client = RecordingDDGS()
        ddg = DuckDuckSearchTool(client=client, max_results=3, region="uk-en", safesearch="off")
        call = ToolCallEvent("duckduckgo_search", arguments='{"query": "test query"}')
        agent = Agent("a", config=TestConfig(call, "done"), tools=[ddg])

        await agent.ask("search")

        assert client.calls == [{"query": "test query", "region": "uk-en", "safesearch": "off", "max_results": 3}]

    async def test_custom_tool_name_in_agent(self) -> None:
        client = RecordingDDGS()
        ddg = DuckDuckSearchTool(client=client, name="web_search")
        call = ToolCallEvent("web_search", arguments='{"query": "AG2 framework"}')
        agent = Agent("a", config=TestConfig(call, "done"), tools=[ddg])

        await agent.ask("search")

        assert client.calls == [IsPartialDict({"query": "AG2 framework"})]

    async def test_missing_query_rejected_before_search(self) -> None:
        client = RecordingDDGS()
        config = TestConfig(ToolCallEvent("duckduckgo_search"), "done")
        agent = Agent("a", config=config, tools=[DuckDuckSearchTool(client=client)])

        with pytest.raises(ValidationError, match="query"):
            await agent.ask("search")

        assert not client.calls


@pytest.mark.asyncio
class TestDuckDuckSearchToolVariable:
    async def test_resolved(self) -> None:
        client = RecordingDDGS()
        ddg = DuckDuckSearchTool(client=client, region=Variable("user_region"), safesearch=Variable())
        call = ToolCallEvent("duckduckgo_search", arguments='{"query": "test query"}')
        agent = Agent(
            "a",
            config=TestConfig(call, "done"),
            tools=[ddg],
            variables={"user_region": "de-de", "safesearch": "off"},
        )

        await agent.ask("search")

        assert client.calls == [{"query": "test query", "region": "de-de", "safesearch": "off", "max_results": 5}]

    async def test_missing_raises(self) -> None:
        client = RecordingDDGS()
        ddg = DuckDuckSearchTool(client=client, safesearch=Variable())
        call = ToolCallEvent("duckduckgo_search", arguments='{"query": "test query"}')
        agent = Agent("a", config=TestConfig(call, "done"), tools=[ddg])

        with pytest.raises(KeyError, match="safesearch"):
            await agent.ask("search")

        assert not client.calls
