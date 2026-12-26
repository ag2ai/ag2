# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from dirty_equals import IsPartialDict
from google.genai import types

from ag2 import Context
from ag2.config.gemini.mappers import build_tools
from ag2.events import ModelMessage, ModelResponse
from ag2.tools.builtin.web_fetch import OnlyTools, UrlSources, WebFetchTool

from .._helpers import GeminiAPI, candidate, generate


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool",
    [
        WebFetchTool(),
        WebFetchTool(strict=True, use_cache=False, response_inclusion="excluded", version="web_fetch_20250910"),
        WebFetchTool(url_sources=UrlSources(user_input="none", client_tool_results=OnlyTools(["search_docs"]))),
        WebFetchTool(url_sources=UrlSources(user_input="none")),
    ],
    ids=["default", "version-gated-options", "only-tools", "no-user-input"],
)
async def test_url_context_ignores_options_gemini_cannot_enforce(
    api: GeminiAPI, context: Context, tool: WebFetchTool
) -> None:
    [schema] = await tool.schemas(context)
    assert build_tools([schema]) == [types.Tool(url_context=types.UrlContext())]
    api.reply(candidate(types.Part(text="ok")))

    assert await generate(api.config, context, tools=[schema]) == ModelResponse(ModelMessage("ok"))
    [request] = api.requests
    assert json.loads(request.content) == IsPartialDict({"tools": [{"urlContext": {}}]})
