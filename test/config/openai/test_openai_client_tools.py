# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import httpx2
import pytest
from dirty_equals import IsPartialDict

from ag2 import Agent, Context, tool
from ag2.events import ModelMessage
from ag2.exceptions import UnsupportedToolError

from ._helpers import MockAPI, ask_client, chat_config, completion


@tool(description="Get weather")
def get_weather(city: str) -> str:
    return f"Sunny in {city}"


@pytest.mark.asyncio
async def test_empty_tools_omits_tools_field(context: Context) -> None:
    api = MockAPI(httpx2.Response(200, json=completion()))
    result = await ask_client(chat_config(api).create(), context)
    assert result.message == ModelMessage("ok")
    assert "tools" not in api.body


@pytest.mark.asyncio
async def test_function_schema_call_and_result_round_trip() -> None:
    call = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
    assistant = {"role": "assistant", "content": None, "tool_calls": [call]}
    payload = completion(choices=[{"index": 0, "message": assistant, "finish_reason": "tool_calls"}])
    api = MockAPI(httpx2.Response(200, json=payload), httpx2.Response(200, json=completion("It is sunny.")))
    agent = Agent("weather", config=chat_config(api), tools=[get_weather])
    reply = await agent.ask("Weather?")
    assert reply.body == "It is sunny."
    first, second = api.bodies
    assert first == IsPartialDict({
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"title": "City", "type": "string"}},
                        "required": ["city"],
                        "additionalProperties": False,
                    },
                },
            }
        ]
    })
    assert second == IsPartialDict({
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": "Weather?"},
            assistant,
            {"role": "tool", "tool_call_id": "call_1", "content": "Sunny in Paris"},
        ]
    })


@pytest.mark.asyncio
async def test_non_function_call_rejected(context: Context) -> None:
    call = {"id": "call_1", "type": "custom", "custom": {"name": "draw", "input": "a square"}}
    msg = {"role": "assistant", "tool_calls": [call]}
    payload = completion(choices=[{"index": 0, "message": msg, "finish_reason": "tool_calls"}])
    api = MockAPI(httpx2.Response(200, json=payload))
    with pytest.raises(UnsupportedToolError, match="custom.*openai-completions"):
        await ask_client(chat_config(api).create(), context)
