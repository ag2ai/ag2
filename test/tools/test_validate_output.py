# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Annotated

import pytest
from pydantic import Field, StringConstraints, ValidationError

from ag2 import Agent, Inject, tool
from ag2.events import ToolCallEvent, ToolErrorEvent, ToolResultEvent, ToolResultsEvent
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.types import FunctionToolSchema


@pytest.mark.asyncio
@pytest.mark.parametrize("validate_output", [None, False, True])
async def test_sync_output_validation_is_opt_in(validate_output: bool | None) -> None:
    # Numeric strings coerce to int; the only valid non-numeric response is an explicit opt-out.
    def count(
        value: str,
    ) -> Annotated[int | Annotated[str, StringConstraints(pattern="^n/a$")], Field(union_mode="left_to_right")]:
        return value

    exposed = tool(count) if validate_output is None else tool(count, validate_output=validate_output)
    numeric = ToolCallEvent(name="count", arguments='{"value": " 42 "}')
    invalid = ToolCallEvent(name="count", arguments='{"value": "unknown"}')
    config = TrackingConfig(TestConfig([numeric, invalid], "done", raise_tool_errors=False))
    agent = Agent("test", config=config, tools=[exposed])

    await agent.ask("Count both")

    initial, follow_up = config.calls
    [schema] = initial.tools
    assert isinstance(schema, FunctionToolSchema)
    assert schema.function.output_schema is not None
    batch = follow_up.messages[-1]
    assert isinstance(batch, ToolResultsEvent)
    first, second = batch.results
    assert first == ToolResultEvent.from_call(numeric, 42 if validate_output else " 42 ")
    if validate_output:
        assert isinstance(second, ToolErrorEvent)
        assert second.parent_id == invalid.id
        assert isinstance(second.error, ValidationError)
        assert [error["type"] for error in second.error.errors()] == ["int_parsing", "string_pattern_mismatch"]
    else:
        assert second == ToolResultEvent.from_call(invalid, "unknown")


@pytest.mark.asyncio
async def test_agent_tool_validates_async_results_after_argument_conversion_and_injection() -> None:
    valid = ToolCallEvent(name="lookup", arguments='{"index": "0"}')
    invalid = ToolCallEvent(name="lookup", arguments='{"index": "1"}')
    config = TrackingConfig(TestConfig([valid, invalid], "done", raise_tool_errors=False))
    agent = Agent("test", config=config, dependencies={"counts": [42, -1]})

    @agent.tool(validate_output=True, output_schema=None)
    async def lookup(index: int, counts: Annotated[list[int], Inject()]) -> Annotated[int, Field(ge=0)]:
        return counts[index]

    await agent.ask("Look up both counts")

    initial, follow_up = config.calls
    [schema] = initial.tools
    assert isinstance(schema, FunctionToolSchema)
    assert schema.function.output_schema is None
    batch = follow_up.messages[-1]
    assert isinstance(batch, ToolResultsEvent)
    first, second = batch.results
    assert first == ToolResultEvent.from_call(valid, 42)
    assert isinstance(second, ToolErrorEvent)
    assert second.parent_id == invalid.id
    assert isinstance(second.error, ValidationError)
    assert [error["type"] for error in second.error.errors()] == ["greater_than_equal"]
