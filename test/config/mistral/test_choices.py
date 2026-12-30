# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Literal

import pytest
from dirty_equals import IsPartialDict
from mistralai.client.models import (
    AssistantMessage,
    ChatCompletionChoice,
    CompletionResponseStreamChoice,
    DeltaMessage,
    FunctionCall,
    ReferenceChunk,
    TextChunk,
    ThinkChunk,
    ToolCall,
)

from ag2 import Context
from ag2.config import MistralConfig
from ag2.events import (
    BaseEvent,
    ModelMessage,
    ModelMessageChunk,
    ModelReasoning,
    ModelResponse,
    ToolCallEvent,
    ToolCallsEvent,
    Usage,
)
from test.config.mistral._helpers import Exchange, complete, completion, stream


async def _choose(
    config: MistralConfig,
    context: Context,
    exchange: Exchange,
    messages: list[AssistantMessage],
    reasons: tuple[Literal["stop", "tool_calls"], Literal["length", "tool_calls"]],
) -> tuple[ModelResponse, list[BaseEvent]]:
    if config.streaming:
        # The second choice may start streaming before the first one.
        chunks = [
            CompletionResponseStreamChoice(
                index=index, delta=DeltaMessage.model_validate(message.model_dump()), finish_reason=reasons[index]
            )
            for index, message in enumerate(messages)
        ]
        exchange.responses.append(stream(*reversed(chunks)))
    else:
        choices = [
            ChatCompletionChoice(index=index, message=message, finish_reason=reasons[index])
            for index, message in enumerate(messages)
        ]
        exchange.responses.append(completion(*choices))

    response, events = await complete(config.copy(n=2), context)

    [request] = exchange.requests
    assert json.loads(request.content) == IsPartialDict({"n": 2, "stream": config.streaming})
    assert response.usage == Usage(prompt_tokens=10, completion_tokens=8, total_tokens=18, cache_read_input_tokens=4)
    return response, events


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
class TestMultipleChoices:
    async def test_only_first_text_and_reasoning_are_emitted(
        self, mistral_config: MistralConfig, context: Context, exchange: Exchange, streaming: bool
    ) -> None:
        messages = [
            AssistantMessage(
                content=[
                    ThinkChunk(thinking=[TextChunk(text=f"reasoning {index}"), ReferenceChunk(reference_ids=[1])]),
                    TextChunk(text=f"answer {index}"),
                    ReferenceChunk(reference_ids=[2]),
                ]
            )
            for index in range(2)
        ]

        response, events = await _choose(
            mistral_config.copy(streaming=streaming), context, exchange, messages, ("stop", "length")
        )

        assert response.message == ModelMessage("answer 0")
        assert response.finish_reason == "stop"
        assert events == [
            ModelReasoning("reasoning 0"),
            *([ModelMessageChunk("answer 0")] if streaming else []),
            ModelMessage("answer 0"),
        ]

    async def test_tool_calls_do_not_share_an_accumulator(
        self, mistral_config: MistralConfig, context: Context, exchange: Exchange, streaming: bool
    ) -> None:
        messages = [
            AssistantMessage(
                tool_calls=[
                    ToolCall(
                        id=f"call_{index}",
                        index=0,
                        function=FunctionCall(name="search", arguments=f'{{"query":"choice {index}"}}'),
                    )
                ]
            )
            for index in range(2)
        ]

        response, events = await _choose(
            mistral_config.copy(streaming=streaming), context, exchange, messages, ("tool_calls", "tool_calls")
        )

        assert response.tool_calls == ToolCallsEvent([
            ToolCallEvent(id="call_0", name="search", arguments='{"query":"choice 0"}')
        ])
        assert response.message is None
        assert response.finish_reason == "tool_calls"
        assert events == []
