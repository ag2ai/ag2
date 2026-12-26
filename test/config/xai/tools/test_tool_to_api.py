# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from dirty_equals import IsPartialDict

from ag2 import Context, tool
from ag2.config.xai.mappers import tool_to_api
from test.config._helpers import search_docs


@pytest.mark.asyncio
async def test_function_tool_to_api(context: Context) -> None:
    [schema] = await tool(search_docs).schemas(context)

    function = tool_to_api(schema).function

    assert (function.name, function.description) == ("search_docs", "Search documentation by query.")
    assert json.loads(function.parameters) == {
        "type": "object",
        "properties": {
            "query": IsPartialDict({"type": "string"}),
            "limit": IsPartialDict({"type": "integer", "minimum": 1, "default": 5}),
        },
        "required": ["query"],
        "additionalProperties": False,
    }
