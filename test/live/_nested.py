# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from ag2 import Context, ToolResult, tool
from ag2.tools.executor import nested_dispatch


async def report(context: Context) -> str:
    async with nested_dispatch(context, allowed=[finish]) as dispatch:
        await dispatch("finish", {})
    return "unexpected"


@tool
def finish() -> ToolResult:
    return ToolResult("finished", final=True, metadata={"source": "host"})
