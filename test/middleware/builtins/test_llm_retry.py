# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent, MemoryStream
from ag2.events import (
    BaseEvent,
    BuiltinToolCallEvent,
    BuiltinToolResultEvent,
    ModelMessage,
    ModelMessageChunk,
    ModelReasoning,
    ToolCallEvent,
)
from ag2.middleware import RetryMiddleware
from ag2.testing import TestConfig, TrackingConfig, Turn
from ag2.tools import ToolResult, tool


class TransientError(Exception):
    pass


class PermanentError(Exception):
    pass


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def _retrying_agent(*script: Turn) -> tuple[Agent[str], TrackingConfig]:
    config = TrackingConfig(TestConfig(*script))
    retry = RetryMiddleware(max_retries=3, retry_on=(TransientError,))
    return Agent("retrying", config=config, tools=[add], middleware=[retry]), config


@pytest.mark.asyncio
class TestRetryMiddleware:
    @pytest.mark.parametrize("failures", [0, 2], ids=["immediate-success", "transient-failures"])
    async def test_stops_at_first_success(self, failures: int) -> None:
        agent, config = _retrying_agent(*(TransientError(f"failure {i}") for i in range(failures)), "Hello!")

        reply = await agent.ask("Hi!")

        assert reply.body == "Hello!"
        assert [call.input_texts for call in config.calls] == [("Hi!",)] * (failures + 1)

    async def test_propagates_final_error_after_three_retries(self) -> None:
        final = TransientError("still failing")
        agent, config = _retrying_agent(TransientError(), TransientError(), TransientError(), final)

        with pytest.raises(TransientError, match="still failing") as caught:
            await agent.ask("Hi!")

        assert caught.value is final
        assert len(config.calls) == 4

    async def test_does_not_retry_errors_outside_retry_on(self) -> None:
        agent, config = _retrying_agent(PermanentError("do not retry"), "never reached")

        with pytest.raises(PermanentError, match="do not retry"):
            await agent.ask("Hi!")

        assert len(config.calls) == 1

    @pytest.mark.parametrize(
        "published",
        [
            ModelMessageChunk("stale "),
            ModelReasoning("half a thought"),
            ModelMessage("stale"),
            BuiltinToolCallEvent("web_search"),
            BuiltinToolResultEvent(parent_id="call-1", result=ToolResult("stale")),
        ],
        ids=["chunk", "reasoning", "message", "builtin-call", "builtin-result"],
    )
    async def test_does_not_retry_after_publishing_output(self, published: BaseEvent) -> None:
        agent, config = _retrying_agent(published, TransientError("stream disconnected"), "would be a second copy")
        stream = MemoryStream()
        seen: list[BaseEvent] = []
        stream.subscribe(lambda event: seen.append(event), sync_to_thread=False)

        with pytest.raises(TransientError, match="stream disconnected"):
            await agent.ask("Hi!", stream=stream)

        assert len(config.calls) == 1
        assert seen.count(published) == 1

    async def test_output_from_an_earlier_call_does_not_block_retries(self) -> None:
        agent, config = _retrying_agent(
            ModelMessageChunk("Let me add those"),
            ToolCallEvent(name="add", arguments='{"a": 1, "b": 2}'),
            TransientError("transient failure"),
            "The answer is 3.",
        )

        reply = await agent.ask("What is 1 + 2?")

        assert reply.body == "The answer is 3."
        first, failed, retried = config.calls
        assert failed.messages != first.messages
        assert retried.messages == failed.messages
