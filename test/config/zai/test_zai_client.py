# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import httpx
import pytest
from dirty_equals import IsPartialDict
from zai.core import APIInternalError
from zai.types.chat.chat_completion import CompletionMessage, CompletionMessageToolCall, Function

from ag2 import Agent, Context
from ag2.config import ZAIConfig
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
from test.config._helpers import search_docs
from test.config.zai._helpers import Exchange, complete, completion, delta, stream


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_server_error_without_retries(
    zai_config: ZAIConfig, exchange: Exchange, context: Context, streaming: bool
) -> None:
    exchange.responses.append(httpx.Response(500, json={"error": {"code": "500", "message": "server unavailable"}}))

    with pytest.raises(APIInternalError, match="server unavailable"):
        await complete(zai_config.copy(streaming=streaming), context)

    assert len(exchange.requests) == 1


@pytest.mark.asyncio
class TestCompletion:
    async def test_text_reasoning_calls_and_usage(
        self, zai_config: ZAIConfig, exchange: Exchange, context: Context, events: list[BaseEvent]
    ) -> None:
        exchange.responses.append(
            httpx.Response(
                200,
                json={
                    "model": "glm-resolved",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "The answer is 42.",
                                "reasoning_content": "thinking...",
                                "tool_calls": [
                                    {
                                        "id": "tc_1",
                                        "type": "function",
                                        "function": {"name": "search_docs", "arguments": {"query": "x"}},
                                    },
                                    {"id": "tc_2", "type": "function", "function": {"name": "ping", "arguments": ""}},
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": None},
                },
            )
        )

        result = await complete(zai_config, context)

        assert result == ModelResponse(
            message=ModelMessage("The answer is 42."),
            tool_calls=ToolCallsEvent([
                ToolCallEvent(id="tc_1", name="search_docs", arguments='{"query": "x"}'),
                ToolCallEvent(id="tc_2", name="ping", arguments="{}"),
            ]),
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        assert (result.model, result.provider, result.finish_reason) == ("glm-resolved", "zai", "tool_calls")
        assert events == [ModelReasoning("thinking..."), ModelMessage("The answer is 42.")]

    async def test_empty_choices_preserve_usage(
        self, zai_config: ZAIConfig, exchange: Exchange, context: Context, events: list[BaseEvent]
    ) -> None:
        exchange.responses.append(
            httpx.Response(
                200, json={"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 0, "total_tokens": 4}}
            )
        )

        result = await complete(zai_config, context)

        assert result == ModelResponse(usage=Usage(prompt_tokens=4, completion_tokens=0, total_tokens=4))
        assert (result.model, result.provider, result.finish_reason) == ("glm-5.2", "zai", None)
        assert events == []

    async def test_incomplete_calls_do_not_hide_valid_calls(
        self, zai_config: ZAIConfig, exchange: Exchange, context: Context
    ) -> None:
        calls = [
            {"id": "bad", "function": None},
            {"id": "", "function": {"name": "alpha", "arguments": "{}"}},
            {"id": "missing-name", "function": {"name": "", "arguments": "{}"}},
            {"id": "good", "function": {"name": "beta", "arguments": "{}"}},
        ]
        exchange.responses.append(
            httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "tool_calls": calls},
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": None,
                },
            )
        )

        result = await complete(zai_config, context)

        assert result == ModelResponse(
            tool_calls=ToolCallsEvent([ToolCallEvent(id="good", name="beta", arguments="{}")])
        )

    async def test_function_call_and_result_round_trip(self, zai_config: ZAIConfig, exchange: Exchange) -> None:
        call = CompletionMessageToolCall(
            id="tc_1", type="function", function=Function(name="search_docs", arguments='{"query":"books","limit":2}')
        )
        exchange.responses.extend([
            completion(CompletionMessage(role="assistant", tool_calls=[call]), finish_reason="tool_calls"),
            completion(CompletionMessage(role="assistant", content="Two matches.")),
        ])
        agent = Agent("research", config=zai_config, tools=[search_docs])

        reply = await agent.ask("Search for books.")

        assert reply.body == "Two matches."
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
                        "parameters": IsPartialDict({
                            "type": "object",
                            "required": ["query"],
                            "additionalProperties": False,
                        }),
                    },
                }
            ],
        })
        assert json.loads(second.content) == IsPartialDict({
            "messages": [
                user,
                {"role": "assistant", "content": None, "tool_calls": [call.model_dump()]},
                {"role": "tool", "tool_call_id": "tc_1", "content": "Found 2 results for books"},
            ],
        })


@pytest.mark.asyncio
class TestStreaming:
    async def test_ordered_events_and_trailing_usage(
        self, zai_config: ZAIConfig, exchange: Exchange, context: Context, events: list[BaseEvent]
    ) -> None:
        exchange.responses.append(
            stream(
                {"model": "glm-resolved", **delta(reasoning_content="hmm")},
                delta(content="Hello "),
                delta(content="world", finish_reason="stop"),
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 4,
                        "completion_tokens": 2,
                        "total_tokens": 6,
                        "prompt_tokens_details": {"cached_tokens": 3},
                        "completion_tokens_details": {"reasoning_tokens": 1},
                    },
                },
            )
        )

        result = await complete(zai_config.copy(streaming=True), context)

        assert result == ModelResponse(
            message=ModelMessage("Hello world"),
            usage=Usage(
                prompt_tokens=4, completion_tokens=2, total_tokens=6, cache_read_input_tokens=3, thinking_tokens=1
            ),
        )
        assert (result.model, result.provider, result.finish_reason) == ("glm-resolved", "zai", "stop")
        assert events == [
            ModelReasoning("hmm"),
            ModelMessageChunk("Hello "),
            ModelMessageChunk("world"),
            ModelMessage("Hello world"),
        ]

    @pytest.mark.parametrize("index", [0, "0"], ids=["numeric", "string"])
    async def test_interleaved_fragments_and_empty_arguments(
        self, zai_config: ZAIConfig, exchange: Exchange, context: Context, events: list[BaseEvent], index: int | str
    ) -> None:
        exchange.responses.append(
            stream(
                delta(tool_calls=[{"index": 1, "id": "tc_2", "function": {"name": "beta"}}]),
                delta(tool_calls=[{"index": index, "id": "tc_1", "function": {"name": "alpha", "arguments": ""}}]),
                delta(tool_calls=[{"index": index, "function": {"arguments": '{"a"'}}]),
                delta(tool_calls=[{"index": 2, "id": "tc_3", "function": None}]),
                delta(tool_calls=[{"index": 2, "function": {"name": "gamma", "arguments": {"b": 2}}}]),
                delta(tool_calls=[{"index": index, "function": {"arguments": ": 1}"}}], finish_reason="tool_calls"),
            )
        )

        result = await complete(zai_config.copy(streaming=True), context)

        assert result == ModelResponse(
            tool_calls=ToolCallsEvent([
                ToolCallEvent(id="tc_1", name="alpha", arguments='{"a": 1}'),
                ToolCallEvent(id="tc_2", name="beta", arguments="{}"),
                ToolCallEvent(id="tc_3", name="gamma", arguments='{"b": 2}'),
            ])
        )
        assert (result.model, result.provider, result.finish_reason) == ("glm-5.2", "zai", "tool_calls")
        assert events == []

    @pytest.mark.parametrize("index", [None, "bad"])
    async def test_unusable_indexes_keep_complete_calls_separate(
        self, zai_config: ZAIConfig, exchange: Exchange, context: Context, index: str | None
    ) -> None:
        exchange.responses.append(
            stream(
                delta(
                    tool_calls=[
                        {"index": index, "id": "first", "function": {"name": "alpha", "arguments": "{}"}},
                        {"index": index, "id": "second", "function": {"name": "beta", "arguments": "{}"}},
                    ],
                    finish_reason="tool_calls",
                )
            )
        )

        result = await complete(zai_config.copy(streaming=True), context)

        assert result.tool_calls == ToolCallsEvent([
            ToolCallEvent(id="first", name="alpha", arguments="{}"),
            ToolCallEvent(id="second", name="beta", arguments="{}"),
        ])

    async def test_missing_usage_and_incomplete_call(
        self, zai_config: ZAIConfig, exchange: Exchange, context: Context, events: list[BaseEvent]
    ) -> None:
        exchange.responses.append(
            stream(
                delta(content="hi", tool_calls=[{"index": 0, "function": {"name": "missing_id"}}]),
                {"choices": [{"index": 0, "delta": None, "finish_reason": "stop"}]},
            )
        )

        result = await complete(zai_config.copy(streaming=True), context)

        assert result == ModelResponse(ModelMessage("hi"), usage=Usage())
        assert result.finish_reason == "stop"
        assert events == [ModelMessageChunk("hi"), ModelMessage("hi")]
