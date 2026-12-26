# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from xai_sdk import tools
from xai_sdk.proto import chat_pb2

from ag2 import Context
from ag2.config.xai.mappers import tool_to_api
from ag2.tools.builtin.web_search import UserLocation, WebSearchTool


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "expected"),
    [
        pytest.param(WebSearchTool(), tools.web_search(), id="defaults"),
        pytest.param(
            WebSearchTool(allowed_domains=["example.com"]),
            tools.web_search(allowed_domains=["example.com"]),
            id="allowed-domains",
        ),
        pytest.param(
            WebSearchTool(blocked_domains=["spam.com"]),
            tools.web_search(excluded_domains=["spam.com"]),
            id="blocked-domains",
        ),
        pytest.param(
            WebSearchTool(
                user_location=UserLocation(
                    country="US", city="San Francisco", region="CA", timezone="America/Los_Angeles"
                )
            ),
            tools.web_search(
                user_location_country="US",
                user_location_city="San Francisco",
                user_location_region="CA",
                user_location_timezone="America/Los_Angeles",
            ),
            id="location",
        ),
        pytest.param(
            WebSearchTool(user_location=UserLocation(country="CA")),
            tools.web_search(user_location_country="CA"),
            id="country-only",
        ),
        pytest.param(
            WebSearchTool(user_location=UserLocation(city="Paris")),
            tools.web_search(user_location_city="Paris"),
            id="city-only",
        ),
    ],
)
async def test_web_search(context: Context, tool: WebSearchTool, expected: chat_pb2.Tool) -> None:
    [schema] = await tool.schemas(context)

    assert tool_to_api(schema) == expected
