# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from anthropic.types import Message, OutputTokensDetails, TextBlock
from anthropic.types import Usage as AnthropicUsage
from dirty_equals import IsPartialDict

from ag2 import Agent, Context
from ag2.config.anthropic import AnthropicConfig
from ag2.events import ModelResponse, Usage, UsageEvent
from test.config.anthropic._helpers import MessagesAPI


def _message(index: int, paused: bool) -> Message:
    return Message(
        id=f"msg_{index}",
        type="message",
        role="assistant",
        model="claude-haiku-4-5",
        content=[TextBlock(type="text", text=f"response {index}")],
        stop_reason="pause_turn" if paused else "end_turn",
        usage=AnthropicUsage(
            input_tokens=10 * index,
            output_tokens=2 * index,
            cache_creation_input_tokens=3 * index,
            cache_read_input_tokens=4 * index,
            output_tokens_details=OutputTokensDetails(thinking_tokens=index),
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("pauses", [0, 1, 2, 6], ids=["no-pause", "one-pause", "two-pauses", "continuation-limit"])
async def test_usage_includes_every_continuation(
    context: Context, config: AnthropicConfig, api: MessagesAPI, streaming: bool, pauses: int
) -> None:
    api.replies.extend(_message(i, i <= pauses) for i in range(1, pauses + 2))
    agent = Agent("assistant", config=config.copy(streaming=streaming, prompt_caching=False))
    reply = await agent.ask("hello", stream=context.stream)

    count = min(pauses + 1, 6)
    assert len(api.requests) == count
    for index, request in enumerate(api.requests):
        assert json.loads(request.content) == IsPartialDict({
            "messages": [
                {"role": "user", "content": "hello"},
                *[
                    {"role": "assistant", "content": [{"type": "text", "text": f"response {i}"}]}
                    for i in range(1, index + 1)
                ],
            ],
        })
    assert reply.body == f"response {count}"
    events = await context.stream.history.get_events()
    [response] = [event for event in events if isinstance(event, ModelResponse)]
    assert response.finish_reason == ("pause_turn" if pauses >= 6 else "end_turn")
    assert response.response_id == f"msg_{count}"
    total = count * (count + 1) // 2
    expected = Usage(
        prompt_tokens=17 * total,
        completion_tokens=2 * total,
        total_tokens=19 * total,
        cache_creation_input_tokens=3 * total,
        cache_read_input_tokens=4 * total,
        thinking_tokens=total,
    )
    assert response.usage == expected
    assert [event.usage for event in events if isinstance(event, UsageEvent)] == [expected]
    report = await reply.usage()
    assert report.total == expected
