# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import httpx2
import pytest
from dirty_equals import IsPartialDict
from mistralai.client.errors import SDKError
from mistralai.client.models import (
    AssistantMessage,
    ChatCompletionChoice,
    CompletionResponseStreamChoice,
    DeltaMessage,
    FunctionCall,
    TextChunk,
    ThinkChunk,
    ToolCall,
)

from ag2 import Agent, Context, tool
from ag2.config import MistralConfig
from ag2.events import (
    ModelMessage,
    ModelMessageChunk,
    ModelReasoning,
    ModelResponse,
    ToolCallEvent,
    ToolCallsEvent,
    Usage,
)
from test.config._helpers import search_docs
from test.config.mistral._helpers import Exchange, complete, completion, stream


def _call(index: int, call_id: str, name: str, arguments: str | dict[str, str]) -> ToolCall:
    return ToolCall(index=index, id=call_id, function=FunctionCall(name=name, arguments=arguments))


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_chat_errors_reach_the_caller(
    mistral_config: MistralConfig, exchange: Exchange, context: Context, streaming: bool
) -> None:
    exchange.responses.append(httpx2.Response(400, json={"message": "invalid model"}))

    with pytest.raises(SDKError) as error:
        await complete(mistral_config.copy(streaming=streaming), context)

    assert error.value.status_code == 400
    assert json.loads(error.value.body) == {"message": "invalid model"}


@pytest.mark.asyncio
class TestNonStreaming:
    @pytest.mark.parametrize("empty_choices", [False, True], ids=["empty-content", "no-choices"])
    async def test_no_message(
        self, mistral_config: MistralConfig, exchange: Exchange, context: Context, empty_choices: bool
    ) -> None:
        choice = ChatCompletionChoice(index=0, message=AssistantMessage(content=""), finish_reason="stop")
        exchange.responses.append(completion() if empty_choices else completion(choice))

        response, events = await complete(mistral_config, context)

        assert response.message is None
        assert response.finish_reason == (None if empty_choices else "stop")
        assert response.tool_calls == ToolCallsEvent([])
        assert events == []

    @pytest.mark.parametrize(
        ("arguments", "expected"),
        [('{"query":"x"}', '{"query":"x"}'), ({"query": "x"}, '{"query": "x"}'), ("", "{}")],
        ids=["string", "object", "empty"],
    )
    async def test_tool_call_arguments(
        self,
        mistral_config: MistralConfig,
        exchange: Exchange,
        context: Context,
        arguments: str | dict[str, str],
        expected: str,
    ) -> None:
        message = AssistantMessage(content=None, tool_calls=[_call(0, "tc_1", "search_docs", arguments)])
        exchange.responses.append(
            completion(ChatCompletionChoice(index=0, message=message, finish_reason="tool_calls"))
        )

        response, events = await complete(mistral_config, context, tools=await tool(search_docs).schemas(context))

        assert response.tool_calls == ToolCallsEvent([ToolCallEvent(id="tc_1", name="search_docs", arguments=expected)])
        assert response.finish_reason == "tool_calls"
        assert response.message is None
        assert events == []

    async def test_skips_only_calls_without_an_id(
        self, mistral_config: MistralConfig, exchange: Exchange, context: Context
    ) -> None:
        message = AssistantMessage(tool_calls=[_call(0, "", "lookup", "{}"), _call(1, "tc_2", "echo", "{}")])
        exchange.responses.append(
            completion(ChatCompletionChoice(index=0, message=message, finish_reason="tool_calls"))
        )

        response, _ = await complete(mistral_config, context)

        assert response.tool_calls == ToolCallsEvent([ToolCallEvent(id="tc_2", name="echo", arguments="{}")])

    async def test_function_call_and_result_round_trip(self, mistral_config: MistralConfig, exchange: Exchange) -> None:
        call = _call(0, "tc_1", "search_docs", '{"query":"books"}')
        exchange.responses.extend([
            completion(
                ChatCompletionChoice(
                    index=0,
                    message=AssistantMessage(content="Checking.", tool_calls=[call]),
                    finish_reason="tool_calls",
                )
            ),
            completion(
                ChatCompletionChoice(index=0, message=AssistantMessage(content="Found books."), finish_reason="stop")
            ),
        ])
        agent = Agent("research", config=mistral_config, tools=[search_docs])

        reply = await agent.ask("Search for books.")

        assert reply.body == "Found books."
        [first, second] = exchange.requests
        user = {"role": "user", "content": "Search for books."}
        assert json.loads(first.content) == IsPartialDict({
            "messages": [user],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "search_docs",
                        "description": "Search documentation by query.",
                        "parameters": IsPartialDict({"type": "object", "required": ["query"]}),
                    },
                }
            ],
        })
        assert json.loads(second.content) == IsPartialDict({
            "messages": [
                user,
                IsPartialDict({"role": "assistant", "content": "Checking.", "tool_calls": [call.model_dump()]}),
                {"role": "tool", "tool_call_id": "tc_1", "content": "Found 5 results for books"},
            ],
        })


@pytest.mark.asyncio
class TestStreaming:
    @pytest.mark.parametrize("model", ["mistral-resolved", ""], ids=["response-model", "configured-fallback"])
    async def test_ordered_reasoning_text_and_final_usage(
        self, mistral_config: MistralConfig, exchange: Exchange, context: Context, model: str
    ) -> None:
        exchange.responses.append(
            stream(
                CompletionResponseStreamChoice(
                    index=0,
                    delta=DeltaMessage(content=[ThinkChunk(thinking=[TextChunk(text="hmm")])]),
                    finish_reason=None,
                ),
                CompletionResponseStreamChoice(index=0, delta=DeltaMessage(content="Hello, "), finish_reason=None),
                CompletionResponseStreamChoice(
                    index=0, delta=DeltaMessage(content=[TextChunk(text="world")]), finish_reason="stop"
                ),
                model=model,
            )
        )

        response, events = await complete(mistral_config.copy(streaming=True), context)

        assert response == ModelResponse(
            message=ModelMessage("Hello, world"),
            usage=Usage(prompt_tokens=10, completion_tokens=8, total_tokens=18, cache_read_input_tokens=4),
        )
        assert (response.model, response.provider, response.finish_reason) == (
            model or "mistral-small-latest",
            "mistral",
            "stop",
        )
        assert events == [
            ModelReasoning("hmm"),
            ModelMessageChunk("Hello, "),
            ModelMessageChunk("world"),
            ModelMessage("Hello, world"),
        ]

    async def test_interleaved_fragments_merge_by_index(
        self, mistral_config: MistralConfig, exchange: Exchange, context: Context
    ) -> None:
        exchange.responses.append(
            stream(
                CompletionResponseStreamChoice(
                    index=0,
                    delta=DeltaMessage(
                        tool_calls=[
                            _call(1, "tc_2", "lookup", '{"id":'),
                            _call(0, "tc_1", "search_docs", '{"query":'),
                        ]
                    ),
                    finish_reason=None,
                ),
                CompletionResponseStreamChoice(
                    index=0,
                    delta=DeltaMessage(
                        tool_calls=[
                            _call(0, "", "", '"x"}'),
                            _call(1, "", "", "42}"),
                        ]
                    ),
                    finish_reason="tool_calls",
                ),
            )
        )

        response, events = await complete(mistral_config.copy(streaming=True), context)

        assert response.tool_calls == ToolCallsEvent([
            ToolCallEvent(id="tc_1", name="search_docs", arguments='{"query":"x"}'),
            ToolCallEvent(id="tc_2", name="lookup", arguments='{"id":42}'),
        ])
        assert response.finish_reason == "tool_calls"
        assert response.message is None
        assert events == []

    async def test_incomplete_calls_are_not_dispatched(
        self, mistral_config: MistralConfig, exchange: Exchange, context: Context
    ) -> None:
        exchange.responses.append(
            stream(
                CompletionResponseStreamChoice(
                    index=0,
                    delta=DeltaMessage(tool_calls=[_call(0, "", "lookup", "{}"), _call(1, "tc_2", "", "")]),
                    finish_reason="tool_calls",
                )
            )
        )

        response, events = await complete(mistral_config.copy(streaming=True), context)

        assert response.tool_calls == ToolCallsEvent([])
        assert events == []
