# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent
from ag2.events import ModelMessage, ModelResponse, ToolCallEvent, Usage
from ag2.testing import TestConfig


def _response(text: str, prompt: int, completion: int) -> ModelResponse:
    return ModelResponse(
        message=ModelMessage(text),
        usage=Usage(prompt_tokens=prompt, completion_tokens=completion),
        model="claude",
        provider="anthropic",
    )


@pytest.mark.asyncio
class TestAgentReplyUsage:
    async def test_single_turn(self) -> None:
        agent = Agent("", config=TestConfig(_response("hi", 12, 3)))

        reply = await agent.ask("Hello")

        usage = await reply.usage()
        assert usage.total == Usage(prompt_tokens=12, completion_tokens=3)
        assert usage.by_model == {"claude": Usage(prompt_tokens=12, completion_tokens=3)}

    async def test_accumulates_over_run(self) -> None:
        agent = Agent("", config=TestConfig(_response("first", 10, 2), _response("second", 5, 1)))

        reply = await agent.ask("Hi")
        reply = await reply.ask("Follow up")

        usage = await reply.usage()
        assert usage.total == Usage(prompt_tokens=15, completion_tokens=3)
        assert [record.usage for record in usage.records] == [
            Usage(prompt_tokens=10, completion_tokens=2),
            Usage(prompt_tokens=5, completion_tokens=1),
        ]

    async def test_equal_cost_delegations_remain_distinct(self) -> None:
        child = Agent("child", config=TestConfig(ModelResponse(ModelMessage("done"), usage=Usage(total_tokens=10))))
        root = Agent(
            "root",
            config=TestConfig(
                [
                    ToolCallEvent(name="task_child", arguments='{"objective":"one"}'),
                    ToolCallEvent(name="task_child", arguments='{"objective":"two"}'),
                ],
                "done",
            ),
            tools=[child.as_tool(description="Work")],
        )

        reply = await root.ask("start")
        usage = await reply.usage()

        assert [record.usage for record in usage.records] == [Usage(total_tokens=10)] * 2
        assert usage.total == Usage(total_tokens=20)
