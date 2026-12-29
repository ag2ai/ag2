# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Mapping

from ag2 import Agent, Context
from ag2.events import ToolCallEvent, ToolResult, ToolResultEvent, ToolResultsEvent
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.final import FunctionDefinition, FunctionToolSchema
from ag2.tools.tool import Tool


async def functions(tool: Tool, context: Context) -> list[FunctionDefinition]:
    definitions = []
    for schema in await tool.schemas(context):
        assert isinstance(schema, FunctionToolSchema)
        definitions.append(schema.function)
    return definitions


async def invoke(
    tool: Tool,
    name: str,
    arguments: Mapping[str, object],
    *,
    variables: Mapping[str, object] | None = None,
    call_id: str = "call-1",
) -> ToolResult:
    """Return the successful tool result as received by the model on the second turn."""
    call = ToolCallEvent(name=name, arguments=json.dumps(arguments), id=call_id)
    config = TrackingConfig(TestConfig(call, "done"))
    await Agent("search", config=config, tools=[tool]).ask("search", variables=variables)

    _, follow_up = config.calls
    results = follow_up.messages[-1]
    assert isinstance(results, ToolResultsEvent)
    [event] = results.results
    assert type(event) is ToolResultEvent
    assert (event.parent_id, event.name) == (call_id, name)
    assert not event.result.final
    return event.result
