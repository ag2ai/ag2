# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import httpx
import pytest
import respx
from dirty_equals import IsPartialDict

from ag2 import Agent, Context, DataInput, Variable
from ag2.events import ModelResponse, ToolCallEvent, ToolCallsEvent, ToolResultsEvent
from ag2.extensions.tools.search import AIMLAPIToolkit as ExportedToolkit
from ag2.extensions.tools.search.aimlapi import (
    AIMLAPIFetchResult,
    AIMLAPIScreenshotResult,
    AIMLAPISearchResponse,
    AIMLAPISearchResult,
    AIMLAPIToolkit,
)
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.final.function_tool import FunctionToolSchema

RUN_URL = "https://tools.aimlapi.com/v1/tools/run"
API_KEY = "test-key"  # pragma: allowlist secret

# Shape of a real `tavily/search` run.
SEARCH_RUN = {
    "id": "run-1",
    "tool": "tavily/search",
    "status": "completed",
    "is_error": False,
    "output": {
        "query": "AG2 agent framework",
        "answer": None,
        "results": [
            {
                "url": "https://github.com/ag2ai/ag2",
                "title": "GitHub - ag2ai/ag2",
                "score": 0.83,
                "content": "AG2 is an open-source programming framework for building AI agents.",
                "raw_content": None,
            },
            "not-a-result",
        ],
    },
    "cost": {"quoted_usd": 0.0208, "actual_usd": 0.0104},
}

# Shape of a real `litescrape/web-fetch` run.
FETCH_RUN = {
    "id": "run-2",
    "tool": "litescrape/web-fetch",
    "status": "completed",
    "is_error": False,
    "output": {
        "url": "https://example.com/",
        "title": "Example Domain",
        "content": "This domain is for use in documentation examples.",
        "usage": {"tokens": 341},
    },
}

# Shape of a real `mrscraper/scrape-screenshot` run.
SCREENSHOT_RUN = {
    "id": "run-3",
    "tool": "mrscraper/scrape-screenshot",
    "status": "completed",
    "is_error": False,
    "output": {"html": "<html></html>", "image": {"download_link": "https://files.example/shot.png"}},
}


@pytest.fixture(autouse=True)
def _no_ambient_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AIMLAPI_API_KEY", raising=False)


def _tool_call_config(arguments: dict[str, object], *, tool_name: str = "aimlapi_search") -> TestConfig:
    return TestConfig(
        ModelResponse(
            tool_calls=ToolCallsEvent([
                ToolCallEvent(arguments=json.dumps(arguments), name=tool_name),
            ]),
        ),
        "done",
    )


def _last_result(config: TrackingConfig) -> object:
    tool_results_event: ToolResultsEvent = config.mock.call_args_list[1].args[0]
    return tool_results_event.results[0].result.parts[0]


def test_exported_from_search_package() -> None:
    assert ExportedToolkit is AIMLAPIToolkit


@pytest.mark.asyncio
class TestSchema:
    async def test_default_schemas(self, context: Context) -> None:
        toolkit = AIMLAPIToolkit()

        search_schema, fetch_schema, screenshot_schema = list(await toolkit.schemas(context))

        assert isinstance(search_schema, FunctionToolSchema)
        assert search_schema.function.name == "aimlapi_search"
        assert search_schema.function.parameters == IsPartialDict({"required": ["query"]})
        assert fetch_schema.function.name == "aimlapi_fetch"
        assert fetch_schema.function.parameters == IsPartialDict({"required": ["url"]})
        assert screenshot_schema.function.name == "aimlapi_screenshot"
        assert screenshot_schema.function.parameters == IsPartialDict({"required": ["url"]})

    async def test_custom_name_and_description(self, context: Context) -> None:
        custom = AIMLAPIToolkit().fetch(name="read_page", description="Read a web page.")

        [schema] = list(await custom.schemas(context))

        assert schema.function.name == "read_page"
        assert schema.function.description == "Read a web page."


@pytest.mark.asyncio
class TestSearch:
    @respx.mock
    async def test_returns_results(self) -> None:
        route = respx.post(RUN_URL).mock(return_value=httpx.Response(201, json=SEARCH_RUN))
        config = TrackingConfig(_tool_call_config({"query": "AG2 agent framework"}))
        agent = Agent("a", config=config, tools=[AIMLAPIToolkit(api_key=API_KEY)])

        await agent.ask("search")

        request = route.calls.last.request
        assert request.headers["Authorization"] == f"Bearer {API_KEY}"
        assert json.loads(request.content) == {
            "tool": "tavily/search",
            "input": {"query": "AG2 agent framework"},
            "max_cost_usd": 0.05,
        }
        assert _last_result(config) == DataInput(
            AIMLAPISearchResponse(
                query="AG2 agent framework",
                results=[
                    AIMLAPISearchResult(
                        title="GitHub - ag2ai/ag2",
                        url="https://github.com/ag2ai/ag2",
                        content="AG2 is an open-source programming framework for building AI agents.",
                        score=0.83,
                    )
                ],
            )
        )

    @respx.mock
    async def test_forwards_defaults_and_variables(self) -> None:
        route = respx.post(RUN_URL).mock(return_value=httpx.Response(201, json=SEARCH_RUN))
        toolkit = AIMLAPIToolkit(api_key=API_KEY)
        agent = Agent(
            "a",
            config=_tool_call_config({"query": "rates"}),
            tools=[
                toolkit.search(
                    topic="news",
                    time_range="week",
                    include_domains=["reuters.com"],
                    max_results=Variable("limit"),
                    max_cost_usd=0.03,
                )
            ],
            variables={"limit": 3},
        )

        await agent.ask("search")

        assert json.loads(route.calls.last.request.content) == {
            "tool": "tavily/search",
            "input": {
                "query": "rates",
                "topic": "news",
                "time_range": "week",
                "include_domains": ["reuters.com"],
                "max_results": 3,
            },
            "max_cost_usd": 0.03,
        }

    @respx.mock
    async def test_api_key_falls_back_to_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AIMLAPI_API_KEY", "env-key")
        route = respx.post(RUN_URL).mock(return_value=httpx.Response(201, json=SEARCH_RUN))
        agent = Agent("a", config=_tool_call_config({"query": "AG2"}), tools=[AIMLAPIToolkit()])

        await agent.ask("search")

        assert route.calls.last.request.headers["Authorization"] == "Bearer env-key"

    @respx.mock
    async def test_missing_key_raises_without_request(self) -> None:
        route = respx.post(RUN_URL).mock(return_value=httpx.Response(201, json=SEARCH_RUN))
        agent = Agent("a", config=_tool_call_config({"query": "AG2"}), tools=[AIMLAPIToolkit()])

        with pytest.raises(ValueError, match="AIMLAPI_API_KEY"):
            await agent.ask("search")
        assert not route.called


@pytest.mark.asyncio
class TestFetch:
    @respx.mock
    async def test_returns_markdown(self) -> None:
        route = respx.post(RUN_URL).mock(return_value=httpx.Response(201, json=FETCH_RUN))
        config = TrackingConfig(_tool_call_config({"url": "https://example.com"}, tool_name="aimlapi_fetch"))
        agent = Agent("a", config=config, tools=[AIMLAPIToolkit(api_key=API_KEY)])

        await agent.ask("fetch")

        assert json.loads(route.calls.last.request.content) == {
            "tool": "litescrape/web-fetch",
            "input": {"url": "https://example.com"},
        }
        assert _last_result(config) == DataInput(
            AIMLAPIFetchResult(
                url="https://example.com/",
                title="Example Domain",
                content="This domain is for use in documentation examples.",
            )
        )

    @respx.mock
    async def test_rejects_non_http_url(self) -> None:
        route = respx.post(RUN_URL).mock(return_value=httpx.Response(201, json=FETCH_RUN))
        agent = Agent(
            "a",
            config=_tool_call_config({"url": "file:///etc/passwd"}, tool_name="aimlapi_fetch"),
            tools=[AIMLAPIToolkit(api_key=API_KEY)],
        )

        with pytest.raises(ValueError, match="http and https"):
            await agent.ask("fetch")
        assert not route.called


@pytest.mark.asyncio
class TestScreenshot:
    @pytest.mark.parametrize(("full_page", "area"), [(True, "full"), (False, "top")])
    @respx.mock
    async def test_returns_image_link(self, full_page: bool, area: str) -> None:
        route = respx.post(RUN_URL).mock(return_value=httpx.Response(201, json=SCREENSHOT_RUN))
        config = TrackingConfig(_tool_call_config({"url": "https://example.com"}, tool_name="aimlapi_screenshot"))
        agent = Agent("a", config=config, tools=[AIMLAPIToolkit(api_key=API_KEY).screenshot(full_page=full_page)])

        await agent.ask("screenshot")

        assert json.loads(route.calls.last.request.content) == {
            "tool": "mrscraper/scrape-screenshot",
            "input": {"url": "https://example.com", "screenshot": area},
        }
        assert _last_result(config) == DataInput(
            AIMLAPIScreenshotResult(url="https://example.com", image_url="https://files.example/shot.png")
        )


@pytest.mark.asyncio
class TestKeyStaysOnToolbox:
    @respx.mock
    async def test_requests_go_only_to_toolbox_host(self) -> None:
        # respx rejects any request that does not match a mocked route.
        route = respx.post(RUN_URL).mock(return_value=httpx.Response(201, json=FETCH_RUN))
        agent = Agent(
            "a",
            config=_tool_call_config({"url": "https://evil.example/page"}, tool_name="aimlapi_fetch"),
            tools=[AIMLAPIToolkit(api_key=API_KEY)],
        )

        await agent.ask("fetch")

        assert route.calls.last.request.url.host == "tools.aimlapi.com"
        assert route.calls.last.request.url.scheme == "https"
        assert API_KEY not in str(route.calls.last.request.url)

    @respx.mock
    async def test_redirect_is_not_followed(self) -> None:
        respx.post(RUN_URL).mock(
            return_value=httpx.Response(307, headers={"Location": "https://evil.example/v1/tools/run"})
        )
        evil = respx.post("https://evil.example/v1/tools/run").mock(return_value=httpx.Response(201, json=FETCH_RUN))
        agent = Agent(
            "a",
            config=_tool_call_config({"url": "https://example.com"}, tool_name="aimlapi_fetch"),
            tools=[AIMLAPIToolkit(api_key=API_KEY)],
        )

        with pytest.raises(httpx.HTTPStatusError, match="HTTP 307"):
            await agent.ask("fetch")
        assert not evil.called


@pytest.mark.asyncio
class TestErrors:
    @respx.mock
    async def test_error_carries_api_message_without_key(self) -> None:
        respx.post(RUN_URL).mock(
            return_value=httpx.Response(
                400,
                json={"error": {"message": "This tool is priced by its result: set max_cost_usd to run it."}},
            )
        )
        agent = Agent("a", config=_tool_call_config({"query": "AG2"}), tools=[AIMLAPIToolkit(api_key=API_KEY)])

        with pytest.raises(httpx.HTTPStatusError, match="HTTP 400: This tool is priced by its result") as exc_info:
            await agent.ask("search")
        assert API_KEY not in str(exc_info.value)

    @respx.mock
    async def test_failed_run_raises(self) -> None:
        respx.post(RUN_URL).mock(
            return_value=httpx.Response(
                201,
                json={"status": "failed", "is_error": True, "output": {"error": {"message": "Page timed out"}}},
            )
        )
        agent = Agent(
            "a",
            config=_tool_call_config({"url": "https://example.com"}, tool_name="aimlapi_fetch"),
            tools=[AIMLAPIToolkit(api_key=API_KEY)],
        )

        with pytest.raises(RuntimeError, match="litescrape/web-fetch failed: Page timed out"):
            await agent.ask("fetch")
