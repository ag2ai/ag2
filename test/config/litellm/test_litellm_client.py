# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import litellm
import pytest
from dirty_equals import IsPartialDict
from fast_depends.use import SerializerCls
from pydantic import BaseModel

from ag2 import Agent, Context, MemoryStream
from ag2.config import LiteLLMConfig
from ag2.events import (
    BaseEvent,
    ModelMessageChunk,
    ModelReasoning,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    Usage,
)
from ag2.response import ResponseSchema
from ag2.tools.final import FunctionDefinition, FunctionToolSchema

from .conftest import FakeProvider

WEATHER_TOOL = FunctionToolSchema(
    function=FunctionDefinition(
        name="get_weather",
        description="Weather for a city.",
        parameters={"type": "object", "properties": {"city": {"type": "string"}}},
    )
)


def _completion(message: dict[str, Any], *, finish_reason: str = "stop", **usage: Any) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15, **usage},
    }


def _chunk(delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def _usage_chunk() -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "test-model",
        "choices": [],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
    }


def _openai_config(provider: FakeProvider, **overrides: Any) -> LiteLLMConfig:
    return LiteLLMConfig(model="openai/test-model", api_key="sk-test", base_url=f"{provider.base_url}/v1", **overrides)


async def _ask(
    config: LiteLLMConfig,
    *,
    stream: MemoryStream | None = None,
    tools: list[FunctionToolSchema] | None = None,
) -> ModelResponse:
    return await config.create()(
        messages=[ModelRequest([TextInput("What is the weather in Paris?")])],
        context=Context(stream=stream or MemoryStream(), prompt=["You are terse."]),
        tools=tools or [],
        response_schema=None,
        serializer=SerializerCls,
    )


def _recording(stream: MemoryStream) -> list[BaseEvent]:
    captured: list[BaseEvent] = []

    async def capture(event: BaseEvent) -> None:
        captured.append(event)

    stream.subscribe(capture)
    return captured


@pytest.mark.asyncio
class TestCompletion:
    async def test_text_reply_and_request_shape(self, fake_provider: FakeProvider) -> None:
        fake_provider.replies.append(_completion({"content": "Sunny."}))

        result = await _ask(_openai_config(fake_provider, temperature=0.2, seed=7))

        assert result.content == "Sunny."
        assert result.provider == "litellm"
        assert result.model == "test-model"
        assert result.response_id == "chatcmpl-1"
        assert result.finish_reason == "stop"
        assert result.usage == Usage(prompt_tokens=12, completion_tokens=3, total_tokens=15)

        [request] = fake_provider.requests
        assert request.path == "/v1/chat/completions"
        assert request.headers == IsPartialDict({"authorization": "Bearer sk-test"})
        assert request.body == {
            "model": "test-model",
            "temperature": 0.2,
            "seed": 7,
            "messages": [
                {"role": "system", "content": "You are terse."},
                {"role": "user", "content": "What is the weather in Paris?"},
            ],
        }

    async def test_unset_options_stay_out_of_the_request(self, fake_provider: FakeProvider) -> None:
        fake_provider.replies.append(_completion({"content": "ok"}))

        await _ask(_openai_config(fake_provider))

        [request] = fake_provider.requests
        assert set(request.body) == {"model", "messages"}

    async def test_tool_call_reply(self, fake_provider: FakeProvider) -> None:
        fake_provider.replies.append(
            _completion(
                {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                        }
                    ],
                },
                finish_reason="tool_calls",
            )
        )

        result = await _ask(_openai_config(fake_provider), tools=[WEATHER_TOOL])

        assert result.message is None
        assert result.finish_reason == "tool_calls"
        assert result.tool_calls == ToolCallsEvent([
            ToolCallEvent(id="call_1", name="get_weather", arguments='{"city": "Paris"}')
        ])
        [request] = fake_provider.requests
        assert request.body == IsPartialDict({
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Weather for a city.",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "additionalProperties": False,
                        },
                    },
                }
            ]
        })

    async def test_reasoning_content_is_sent_as_reasoning(self, fake_provider: FakeProvider) -> None:
        fake_provider.replies.append(_completion({"content": "42", "reasoning_content": "6 times 7."}))
        stream = MemoryStream()
        events = _recording(stream)

        result = await _ask(_openai_config(fake_provider), stream=stream)

        assert result.content == "42"
        assert [e.content for e in events if isinstance(e, ModelReasoning)] == ["6 times 7."]

    async def test_cache_and_reasoning_usage(self, fake_provider: FakeProvider) -> None:
        fake_provider.replies.append(
            _completion(
                {"content": "ok"},
                prompt_tokens_details={"cached_tokens": 8, "cache_write_tokens": 2},
                completion_tokens_details={"reasoning_tokens": 1},
            )
        )

        result = await _ask(_openai_config(fake_provider))

        assert result.usage == Usage(
            prompt_tokens=12,
            completion_tokens=3,
            total_tokens=15,
            cache_read_input_tokens=8,
            cache_creation_input_tokens=2,
            thinking_tokens=1,
        )

    async def test_cache_read_without_cache_write(self, fake_provider: FakeProvider) -> None:
        fake_provider.replies.append(_completion({"content": "ok"}, prompt_tokens_details={"cached_tokens": 8}))

        result = await _ask(_openai_config(fake_provider))

        assert result.usage == Usage(prompt_tokens=12, completion_tokens=3, total_tokens=15, cache_read_input_tokens=8)

    async def test_response_schema_becomes_json_schema_format(self, fake_provider: FakeProvider) -> None:
        class Weather(BaseModel):
            city: str
            celsius: int

        fake_provider.replies.append(_completion({"content": '{"city": "Paris", "celsius": 21}'}))

        await _ask_with_schema(_openai_config(fake_provider), ResponseSchema(Weather))

        [request] = fake_provider.requests
        assert request.body == IsPartialDict({
            "response_format": {
                "type": "json_schema",
                "json_schema": IsPartialDict({
                    "name": "Weather",
                    "strict": True,
                    "schema": IsPartialDict({
                        "type": "object",
                        "required": ["city", "celsius"],
                        "additionalProperties": False,
                    }),
                }),
            }
        })


async def _ask_with_schema(config: LiteLLMConfig, schema: ResponseSchema[Any]) -> ModelResponse:
    return await config.create()(
        messages=[ModelRequest([TextInput("Weather?")])],
        context=Context(stream=MemoryStream()),
        tools=[],
        response_schema=schema,
        serializer=SerializerCls,
    )


@pytest.mark.asyncio
class TestStreaming:
    async def test_text_chunks_and_usage(self, fake_provider: FakeProvider) -> None:
        fake_provider.replies.append([
            _chunk({"role": "assistant", "content": "Sun"}),
            _chunk({"content": "ny."}),
            _chunk({}, "stop"),
            _usage_chunk(),
        ])
        stream = MemoryStream()
        events = _recording(stream)

        result = await _ask(_openai_config(fake_provider, streaming=True), stream=stream)

        assert result.content == "Sunny."
        assert result.finish_reason == "stop"
        # LiteLLM's stream builder reports zero reasoning tokens rather than leaving the field out.
        assert result.usage == Usage(prompt_tokens=12, completion_tokens=3, total_tokens=15, thinking_tokens=0)
        assert [e.content for e in events if isinstance(e, ModelMessageChunk)] == ["Sun", "ny."]
        [request] = fake_provider.requests
        assert request.body == IsPartialDict({"stream": True, "stream_options": {"include_usage": True}})

    async def test_tool_call_fragments_assemble_per_index(self, fake_provider: FakeProvider) -> None:
        fake_provider.replies.append([
            _chunk({
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_a",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": ""},
                    }
                ]
            }),
            _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"city": '}}]}),
            _chunk({
                "tool_calls": [
                    {
                        "index": 1,
                        "id": "call_b",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": ""},
                    }
                ]
            }),
            _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]}),
            _chunk({"tool_calls": [{"index": 1, "function": {"arguments": '{"city": "Rome"}'}}]}),
            _chunk({}, "tool_calls"),
            _usage_chunk(),
        ])

        result = await _ask(_openai_config(fake_provider, streaming=True), tools=[WEATHER_TOOL])

        assert result.finish_reason == "tool_calls"
        assert result.tool_calls == ToolCallsEvent([
            ToolCallEvent(id="call_a", name="get_weather", arguments='{"city": "Paris"}'),
            ToolCallEvent(id="call_b", name="get_weather", arguments='{"city": "Rome"}'),
        ])


def _anthropic_message(**usage: int) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-test",
        "content": [{"type": "text", "text": "Sunny."}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 4, **usage},
    }


def _anthropic_config(provider: FakeProvider, **overrides: Any) -> LiteLLMConfig:
    return LiteLLMConfig(model="anthropic/claude-test", api_key="sk-ant-test", base_url=provider.base_url, **overrides)


@pytest.mark.asyncio
class TestProviderTranslation:
    async def test_unsupported_param_is_dropped_by_default(self, fake_provider: FakeProvider) -> None:
        fake_provider.replies.append(_anthropic_message())

        result = await _ask(_anthropic_config(fake_provider, frequency_penalty=0.5, max_tokens=64))

        assert result.content == "Sunny."
        [request] = fake_provider.requests
        assert request.path == "/v1/messages"
        assert request.headers == IsPartialDict({"x-api-key": "sk-ant-test"})
        assert request.body == IsPartialDict({
            "model": "claude-test",
            "max_tokens": 64,
            "system": [IsPartialDict({"type": "text", "text": "You are terse."})],
        })
        assert "frequency_penalty" not in request.body

    async def test_drop_params_off_lets_litellm_refuse_the_param(self, fake_provider: FakeProvider) -> None:
        with pytest.raises(litellm.UnsupportedParamsError):
            await _ask(_anthropic_config(fake_provider, frequency_penalty=0.5, drop_params=False))

        assert fake_provider.requests == []

    async def test_anthropic_cache_usage_counts_inside_prompt_tokens(self, fake_provider: FakeProvider) -> None:
        fake_provider.replies.append(_anthropic_message(cache_creation_input_tokens=20, cache_read_input_tokens=30))

        result = await _ask(_anthropic_config(fake_provider))

        assert result.usage == Usage(
            prompt_tokens=60,
            completion_tokens=4,
            total_tokens=64,
            cache_read_input_tokens=30,
            cache_creation_input_tokens=20,
            thinking_tokens=0,
        )


@pytest.mark.asyncio
async def test_agent_runs_on_litellm_config(fake_provider: FakeProvider) -> None:
    fake_provider.replies.append(_completion({"content": "Hello from LiteLLM."}))
    agent = Agent("assistant", prompt="Be brief.", config=_openai_config(fake_provider))

    reply = await agent.ask("Say hello.")

    assert reply.body == "Hello from LiteLLM."
    [request] = fake_provider.requests
    assert request.body == IsPartialDict({
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Say hello."},
        ]
    })
