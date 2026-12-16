# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Annotated, cast

import pytest
from pydantic import ValidationError

from ag2 import Agent, Inject, tool
from ag2.events import ToolCallEvent, ToolErrorEvent, ToolResultEvent
from ag2.testing import TestConfig, TrackingConfig


def _count(value: str) -> int:
    return cast(int, value)


@pytest.mark.asyncio
@pytest.mark.parametrize("validate_output", [None, False, True])
async def test_sync_output_validation_is_opt_in(validate_output: bool | None) -> None:
    count = tool(_count) if validate_output is None else tool(_count, validate_output=validate_output)
    numeric = ToolCallEvent(name="_count", arguments='{"value": "42"}')
    invalid = ToolCallEvent(name="_count", arguments='{"value": "unknown"}')
    config = TrackingConfig(TestConfig([numeric, invalid], "done", raise_tool_errors=False))
    agent = Agent("test", config=config, tools=[count])

    reply = await agent.ask("Count both")

    assert reply.body == "done"
    first, second = config.mock.call_args_list[1].args[0].results
    assert first == ToolResultEvent.from_call(numeric, 42 if validate_output else "42")
    if validate_output:
        assert isinstance(second, ToolErrorEvent)
        assert isinstance(second.error, ValidationError)
    else:
        assert second == ToolResultEvent.from_call(invalid, "unknown")


@pytest.mark.asyncio
async def test_agent_tool_validates_async_results_after_argument_conversion_and_injection() -> None:
    valid = ToolCallEvent(name="lookup", arguments='{"index": "0"}')
    invalid = ToolCallEvent(name="lookup", arguments='{"index": "1"}')
    config = TestConfig(valid, invalid, "done", raise_tool_errors=False)
    agent = Agent("test", config=config, dependencies={"counts": [42, "unknown"]})

    @agent.tool(validate_output=True)
    async def lookup(index: int, counts: Annotated[list[int], Inject()]) -> int:
        return counts[index]

    seen: list[ToolResultEvent] = []
    async with agent.run("Look up both counts") as run:
        run.stream.where(ToolResultEvent).subscribe(lambda event: seen.append(event))
        reply = await run.result()

    assert reply.body == "done"
    first, second = seen
    assert first == ToolResultEvent.from_call(valid, 42)
    assert isinstance(second, ToolErrorEvent)
    assert isinstance(second.error, ValidationError)
