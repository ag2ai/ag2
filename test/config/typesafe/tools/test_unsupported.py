# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context, tool
from ag2.config.typesafe.mappers import tool_to_api
from ag2.exceptions import UnsupportedToolError
from ag2.tools.tool import Tool
from test.config._helpers import builtin_tools, tool_id


@tool
def lookup(order_id: str) -> str:
    return order_id


@pytest.mark.asyncio
@pytest.mark.parametrize("rejected", [lookup, *builtin_tools()], ids=tool_id)
async def test_every_tool_is_rejected(rejected: Tool, context: Context) -> None:
    schemas = await rejected.schemas(context)

    assert schemas
    for schema in schemas:
        with pytest.raises(UnsupportedToolError, match=f"`{schema.type}`.*`typesafe`"):
            tool_to_api(schema)
