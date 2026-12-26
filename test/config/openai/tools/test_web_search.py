# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context
from ag2.config.openai.mappers import responses_api_includes, tool_to_responses_api
from ag2.tools.builtin.web_search import UserLocation, WebSearchTool


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "options"),
    [
        (WebSearchTool(), {}),
        (WebSearchTool(search_context_size="high"), {"search_context_size": "high"}),
        (WebSearchTool(max_uses=5), {"max_uses": 5}),
        (WebSearchTool(search_context_size="low", max_uses=3), {"search_context_size": "low", "max_uses": 3}),
        (
            WebSearchTool(user_location=UserLocation(city="San Francisco", region="California", country="US")),
            {
                "user_location": {
                    "type": "approximate",
                    "city": "San Francisco",
                    "region": "California",
                    "country": "US",
                }
            },
        ),
        (
            WebSearchTool(user_location=UserLocation(country="DE", timezone="Europe/Berlin")),
            {"user_location": {"type": "approximate", "country": "DE", "timezone": "Europe/Berlin"}},
        ),
        (
            WebSearchTool(allowed_domains=["example.com", "docs.example.com"]),
            {"filters": {"allowed_domains": ["example.com", "docs.example.com"]}},
        ),
    ],
    ids=["defaults", "context-size", "max-uses", "combined", "location", "partial-location", "allowed-domains"],
)
async def test_responses_web_search_requests_sources(
    context: Context, tool: WebSearchTool, options: dict[str, object]
) -> None:
    [schema] = await tool.schemas(context)
    assert tool_to_responses_api(schema) == {"type": "web_search", **options}
    assert responses_api_includes([schema]) == ["web_search_call.action.sources"]


def test_no_tools_request_no_includes() -> None:
    assert responses_api_includes([]) == []
