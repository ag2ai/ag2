# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""AI/ML API Toolbox search, fetch and screenshot extension for AG2.

The AI/ML API Toolbox (``https://tools.aimlapi.com``) runs hosted tools from many
data providers behind one REST endpoint and one AI/ML API key. This extension
wraps three of them as agent tools: web search, reading a page as markdown, and
taking a screenshot of a page. Runs are billed per call to the AI/ML API account
that owns the key.

Maintainer: afzalsag
Docs: https://docs.ag2.ai/docs/user-guide/extensions/tools/search/aimlapi/
"""

import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

import httpx
from pydantic import Field

from ag2.annotations import Context, Variable
from ag2.events import ToolResult
from ag2.middleware import ToolMiddleware
from ag2.tools.builtin._resolve import resolve_variable
from ag2.tools.final import Toolkit, tool
from ag2.tools.final.function_tool import FunctionTool

_API_KEY_ENV_VAR = "AIMLAPI_API_KEY"  # pragma: allowlist secret

# The key is only ever sent to this exact origin; it is not configurable so the
# toolkit cannot be pointed at another host by mistake.
_TOOLBOX_URL = "https://tools.aimlapi.com"
_RUN_PATH = "/v1/tools/run"

# Toolbox tool ids backing each agent tool.
_SEARCH_TOOL = "tavily/search"
_FETCH_TOOL = "litescrape/web-fetch"
_SCREENSHOT_TOOL = "mrscraper/scrape-screenshot"

# Search is priced by its result, so the Toolbox requires an upper bound per run.
# A Tavily search costs at most about $0.02 today; 0.05 leaves headroom.
_DEFAULT_SEARCH_MAX_COST_USD = 0.05

_SAFE_URL_SCHEMES = {"http", "https"}


@dataclass(slots=True)
class AIMLAPISearchResult:
    title: str
    url: str
    content: str = ""
    score: float | None = None


@dataclass(slots=True)
class AIMLAPISearchResponse:
    query: str
    answer: str = ""
    results: list[AIMLAPISearchResult] = field(default_factory=list)


@dataclass(slots=True)
class AIMLAPIFetchResult:
    url: str
    title: str = ""
    content: str = ""


@dataclass(slots=True)
class AIMLAPIScreenshotResult:
    url: str
    image_url: str = ""


def _text(raw: Any, key: str) -> str:
    """Return ``raw[key]`` when *raw* is a mapping holding a string there, else ``""``."""
    if not isinstance(raw, dict):
        return ""
    value = raw.get(key)
    return value if isinstance(value, str) else ""


def _items(raw: dict[str, Any], key: str) -> list[dict[str, Any]]:
    """Return the mappings inside the list at ``raw[key]``, skipping anything else."""
    items = raw.get(key)
    return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _check_url(url: str) -> None:
    if urlparse(url).scheme.lower() not in _SAFE_URL_SCHEMES:
        raise ValueError(f"Only http and https URLs are supported, got {url!r}")


def _error_message(raw: Any) -> str:
    """Pull the human-readable message out of a Toolbox error payload."""
    if not isinstance(raw, dict):
        return ""
    error = raw.get("error")
    return _text(error, "message") or _text(raw, "message")


def _raise_for_status(response: httpx.Response) -> None:
    """Raise ``httpx.HTTPStatusError`` carrying the Toolbox's own error message.

    The API key travels in the ``Authorization`` header, never in the URL, so
    neither the message nor the request URL attached to the error exposes it.
    Redirects are not followed and surface here as errors.
    """
    if response.is_success:
        return

    try:
        detail = _error_message(response.json())
    except ValueError:
        detail = ""

    message = f"AI/ML API Toolbox returned HTTP {response.status_code}"
    if detail:
        message += f": {detail}"
    raise httpx.HTTPStatusError(message, request=response.request, response=response)


async def _run(
    client_kwargs: dict[str, Any],
    api_key: str | None,
    tool_id: str,
    tool_input: dict[str, Any],
    *,
    max_cost_usd: float | None = None,
) -> dict[str, Any]:
    """Run one Toolbox tool and return its ``output`` object.

    Args:
        client_kwargs: Keyword arguments for the ``httpx.AsyncClient`` to open.
        api_key: Explicit API key. When empty, ``AIMLAPI_API_KEY`` is read from the environment.
        tool_id: Toolbox tool id, e.g. ``"tavily/search"``.
        tool_input: Tool arguments. Entries with a ``None`` value are dropped.
        max_cost_usd: Upper bound for the run, required by result-priced tools.

    Returns:
        The tool's ``output`` object, or an empty dict when it is not an object.

    Raises:
        ValueError: If no API key is configured.
        httpx.HTTPStatusError: If the Toolbox answers with a non-2xx status code.
        RuntimeError: If the run finished with an error.
    """
    key = api_key or os.environ.get(_API_KEY_ENV_VAR)
    if not key:
        raise ValueError(f"An AI/ML API key is required: pass api_key=... or set {_API_KEY_ENV_VAR}.")

    body: dict[str, Any] = {
        "tool": tool_id,
        "input": {k: v for k, v in tool_input.items() if v is not None},
    }
    if max_cost_usd is not None:
        body["max_cost_usd"] = max_cost_usd

    async with httpx.AsyncClient(**client_kwargs) as client:
        response = await client.post(
            f"{_TOOLBOX_URL}{_RUN_PATH}",
            json=body,
            headers={"Authorization": f"Bearer {key}"},
        )
        _raise_for_status(response)
        raw = response.json()

    if not isinstance(raw, dict):
        return {}

    output = raw.get("output")
    if raw.get("is_error") or raw.get("status") not in (None, "completed"):
        detail = _error_message(output) or _error_message(raw) or _text(raw, "status") or "unknown error"
        raise RuntimeError(f"AI/ML API tool {tool_id} failed: {detail}")

    return output if isinstance(output, dict) else {}


class AIMLAPIToolkit(Toolkit):
    """Toolkit that exposes AI/ML API Toolbox web tools to an agent.

    The three tools run hosted Toolbox tools with one AI/ML API key:
      - ``aimlapi_search``: web search with ranked titles, URLs and page text (Tavily)
      - ``aimlapi_fetch``: read one URL and return its content as markdown
      - ``aimlapi_screenshot``: capture a screenshot of one URL and return an image link

    By default, passing the whole toolkit to an agent registers all three tools.
    To use a subset, or to customise per-tool defaults, call the factory
    methods and pass the returned tools to the agent::

        toolkit = AIMLAPIToolkit()

        # all tools
        agent = Agent("a", config=config, tools=[toolkit])

        # only search, news results
        agent = Agent("a", config=config, tools=[toolkit.search(topic="news", max_results=5)])

    When ``api_key`` is omitted, ``AIMLAPI_API_KEY`` is read from the
    environment at call time. The key is sent only to ``https://tools.aimlapi.com``
    and redirects are not followed.
    """

    __slots__ = ("_api_key", "_timeout", "_proxy", "_verify")

    def __init__(
        self,
        api_key: str | None = None,
        *,
        timeout: float = 120.0,
        proxy: str | None = None,
        verify: bool = True,
        max_results: int | Variable | None = None,
        topic: Literal["general", "news", "finance"] | Variable | None = None,
        middleware: Iterable[ToolMiddleware] = (),
    ) -> None:
        """Build the toolkit and its three default tools.

        Args:
            api_key: AI/ML API key, sent as ``Authorization: Bearer <key>``.
                Falls back to ``AIMLAPI_API_KEY``.
            timeout: Per-request timeout in seconds. Tool runs are synchronous,
                so this covers the whole run.
            proxy: Proxy URL for the outgoing HTTP connection.
            verify: Whether to verify the server's TLS certificate.
            max_results: Default number of search results (0-20, API default 10).
            topic: Default search category: ``"general"``, ``"news"`` or ``"finance"``.
            middleware: Middleware applied to every tool in the toolkit.
        """
        self._api_key = api_key
        self._timeout = timeout
        self._proxy = proxy
        self._verify = verify

        super().__init__(
            self.search(max_results=max_results, topic=topic),
            self.fetch(),
            self.screenshot(),
            name="aimlapi_toolkit",
            middleware=middleware,
        )

    def search(
        self,
        *,
        max_results: int | Variable | None = None,
        topic: Literal["general", "news", "finance"] | Variable | None = None,
        time_range: Literal["day", "week", "month", "year"] | Variable | None = None,
        include_domains: list[str] | Variable | None = None,
        max_cost_usd: float | Variable = _DEFAULT_SEARCH_MAX_COST_USD,
        name: str = "aimlapi_search",
        description: str = (
            "Search the web. Returns ranked results with titles, URLs, and a snippet of each page's text."
        ),
        middleware: Iterable[ToolMiddleware] = (),
    ) -> FunctionTool:
        """Build the web search tool.

        Args:
            max_results: Number of results to return (0-20, API default 10).
            topic: Search category: ``"general"`` (default), ``"news"`` or ``"finance"``.
            time_range: Only return pages published or updated within this window.
            include_domains: Restrict results to these domains.
            max_cost_usd: Upper bound in USD for one search run (defaults to 0.05).
            name: Tool name registered with the agent.
            description: Tool description shown to the model.
            middleware: Middleware applied to this tool.

        Returns:
            A ``FunctionTool`` that runs the Toolbox ``tavily/search`` tool.
        """
        api_key = self._api_key
        client_kwargs = self._client_kwargs()

        @tool(name=name, description=description, middleware=middleware)
        async def aimlapi_search(
            query: Annotated[str, Field(description="The search query string.")],
            ctx: Context,
        ) -> ToolResult:
            """Search the web through the AI/ML API Toolbox and return ranked results."""
            output = await _run(
                client_kwargs,
                api_key,
                _SEARCH_TOOL,
                {
                    "query": query,
                    "max_results": resolve_variable(max_results, ctx, param_name="max_results"),
                    "topic": resolve_variable(topic, ctx, param_name="topic"),
                    "time_range": resolve_variable(time_range, ctx, param_name="time_range"),
                    "include_domains": resolve_variable(include_domains, ctx, param_name="include_domains"),
                },
                max_cost_usd=resolve_variable(max_cost_usd, ctx, param_name="max_cost_usd"),
            )
            return ToolResult(
                AIMLAPISearchResponse(
                    query=query,
                    answer=_text(output, "answer"),
                    results=[
                        AIMLAPISearchResult(
                            title=_text(item, "title"),
                            url=_text(item, "url"),
                            content=_text(item, "content"),
                            score=_number(item.get("score")),
                        )
                        for item in _items(output, "results")
                    ],
                )
            )

        return aimlapi_search

    def fetch(
        self,
        *,
        max_tokens: int | Variable | None = None,
        name: str = "aimlapi_fetch",
        description: str = "Fetch a web page and return its main content as markdown, with its title.",
        middleware: Iterable[ToolMiddleware] = (),
    ) -> FunctionTool:
        """Build the page fetch tool.

        Args:
            max_tokens: Trim the page content to this many tokens (500 or more).
            name: Tool name registered with the agent.
            description: Tool description shown to the model.
            middleware: Middleware applied to this tool.

        Returns:
            A ``FunctionTool`` that runs the Toolbox ``litescrape/web-fetch`` tool.
        """
        api_key = self._api_key
        client_kwargs = self._client_kwargs()

        @tool(name=name, description=description, middleware=middleware)
        async def aimlapi_fetch(
            url: Annotated[str, Field(description="The http or https URL of the page to fetch.")],
            ctx: Context,
        ) -> ToolResult:
            """Fetch one web page through the AI/ML API Toolbox and return it as markdown."""
            _check_url(url)
            output = await _run(
                client_kwargs,
                api_key,
                _FETCH_TOOL,
                {"url": url, "max_tokens": resolve_variable(max_tokens, ctx, param_name="max_tokens")},
            )
            return ToolResult(
                AIMLAPIFetchResult(
                    url=_text(output, "url") or url,
                    title=_text(output, "title"),
                    content=_text(output, "content"),
                )
            )

        return aimlapi_fetch

    def screenshot(
        self,
        *,
        full_page: bool | Variable = True,
        name: str = "aimlapi_screenshot",
        description: str = "Take a screenshot of a rendered web page and return a link to the image.",
        middleware: Iterable[ToolMiddleware] = (),
    ) -> FunctionTool:
        """Build the page screenshot tool.

        Args:
            full_page: Capture the entire scroll height (default) instead of the visible viewport only.
            name: Tool name registered with the agent.
            description: Tool description shown to the model.
            middleware: Middleware applied to this tool.

        Returns:
            A ``FunctionTool`` that runs the Toolbox ``mrscraper/scrape-screenshot`` tool.
        """
        api_key = self._api_key
        client_kwargs = self._client_kwargs()

        @tool(name=name, description=description, middleware=middleware)
        async def aimlapi_screenshot(
            url: Annotated[str, Field(description="The http or https URL of the page to capture.")],
            ctx: Context,
        ) -> ToolResult:
            """Capture a screenshot of one web page through the AI/ML API Toolbox."""
            _check_url(url)
            full = resolve_variable(full_page, ctx, param_name="full_page")
            output = await _run(
                client_kwargs,
                api_key,
                _SCREENSHOT_TOOL,
                {"url": url, "screenshot": "full" if full else "top"},
            )
            return ToolResult(AIMLAPIScreenshotResult(url=url, image_url=_text(output.get("image"), "download_link")))

        return aimlapi_screenshot

    def _client_kwargs(self) -> dict[str, Any]:
        """Snapshot the connection settings as ``httpx.AsyncClient`` keyword arguments."""
        return {
            "timeout": self._timeout,
            "proxy": self._proxy,
            "verify": self._verify,
            "follow_redirects": False,
        }
