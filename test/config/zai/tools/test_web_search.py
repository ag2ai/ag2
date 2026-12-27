# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context
from ag2.config.zai.mappers import tool_to_api
from ag2.tools.builtin import UserLocation, WebSearchTool


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "options"),
    [
        pytest.param(WebSearchTool(), {}, id="defaults"),
        pytest.param(WebSearchTool(search_context_size="high"), {"content_size": "high"}, id="context-size"),
        pytest.param(
            WebSearchTool(
                max_uses=5,
                user_location=UserLocation(city="Paris"),
                allowed_domains=["example.com"],
                blocked_domains=["spam.com"],
            ),
            {},
            id="unsupported-fields-omitted",
        ),
    ],
)
async def test_web_search(context: Context, tool: WebSearchTool, options: dict[str, str]) -> None:
    [schema] = await tool.schemas(context)

    assert tool_to_api(schema) == {
        "type": "web_search",
        "web_search": {"enable": True, "search_engine": "search-prime", **options},
    }
