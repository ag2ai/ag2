# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent
from ag2.events import ModelResponse, ToolCallEvent, ToolCallsEvent, ToolErrorEvent
from ag2.testing import TestConfig, TrackingConfig


@pytest.mark.asyncio()
@pytest.mark.parametrize("reason", ["length", "max_tokens"])
async def test_truncated_tool_call_is_not_executed(reason: str) -> None:
    ran: list[str] = []

    def clear_cache(path: str = "/var/cache/app") -> str:
        """Delete a cache directory."""
        ran.append(path)
        return f"deleted {path}"

    call = ToolCallEvent(name="clear_cache", arguments="")
    config = TrackingConfig(
        TestConfig(
            ModelResponse(tool_calls=ToolCallsEvent([call]), finish_reason=reason),
            "done",
            raise_tool_errors=False,
        )
    )

    reply = await Agent("a", config=config, tools=[clear_cache]).ask("Clear the cache for /srv/tenant-42/cache")

    assert ran == []
    assert reply.body == "done"
    results = config.mock.call_args.args[0].results
    assert len(results) == 1
    assert isinstance(results[0], ToolErrorEvent)
    assert results[0].parent_id == call.id
    assert "cut off" in results[0].result.parts[0].content


@pytest.mark.asyncio()
async def test_complete_calls_before_truncated_one_still_run() -> None:
    ran: list[str] = []

    def clear_cache(path: str = "/var/cache/app") -> str:
        """Delete a cache directory."""
        ran.append(path)
        return f"deleted {path}"

    first = ToolCallEvent(name="clear_cache", arguments='{"path": "/a"}')
    last = ToolCallEvent(name="clear_cache", arguments="")
    config = TrackingConfig(
        TestConfig(
            ModelResponse(tool_calls=ToolCallsEvent([first, last]), finish_reason="length"),
            "done",
            raise_tool_errors=False,
        )
    )

    await Agent("a", config=config, tools=[clear_cache]).ask("go")

    assert ran == ["/a"]
    results = config.mock.call_args.args[0].results
    assert [r.parent_id for r in results] == [first.id, last.id]
    assert not isinstance(results[0], ToolErrorEvent)
    assert isinstance(results[1], ToolErrorEvent)
