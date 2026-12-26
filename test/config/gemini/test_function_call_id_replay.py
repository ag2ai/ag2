# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Literal

import pytest
from dirty_equals import IsPartialDict
from google.genai import types

from ag2 import Agent, Context
from ag2.config.gemini.events import GeminiToolCallEvent
from ag2.events import ModelMessage, ModelResponse, ToolCallsEvent

from ._helpers import GeminiAPI, candidate, get_weather


@pytest.mark.asyncio
@pytest.mark.parametrize("supplied_ids", [True, False], ids=["provider-ids", "generated-ids"])
@pytest.mark.parametrize(
    ("cities", "layout"),
    [
        (("Paris",), "response"),
        (("Paris",), "one-chunk"),
        (("Paris", "Tokyo"), "response"),
        (("Paris", "Tokyo"), "one-chunk"),
        (("Paris", "Tokyo"), "split-chunks"),
    ],
)
async def test_function_call_ids_link_results_on_the_next_request(
    api: GeminiAPI,
    context: Context,
    cities: tuple[str, ...],
    layout: Literal["response", "one-chunk", "split-chunks"],
    supplied_ids: bool,
) -> None:
    streaming = layout != "response"
    parts = [
        types.Part(
            function_call=types.FunctionCall(
                id=f"call-{city}" if supplied_ids else None, name="get_weather", args={"city": city}
            ),
            thought_signature=b"sig" if i == 0 else None,
        )
        for i, city in enumerate(cities)
    ]
    chunks = [candidate(part) for part in parts] if layout == "split-chunks" else [candidate(*parts)]
    api.reply(*chunks, streaming=streaming)
    api.reply_parts(types.Part(text="Done"), streaming=streaming)
    agent = Agent("weather", config=api.config.copy(streaming=streaming), tools=[get_weather])

    reply = await agent.ask("Check the weather.", stream=context.stream)

    assert reply.response == ModelResponse(ModelMessage("Done"))
    [calls, final] = [e for e in await context.stream.history.get_events() if isinstance(e, ModelResponse)]
    assert final == reply.response
    ids = [call.id for call in calls.tool_calls.calls]
    assert len(set(ids)) == len(cities) and all(ids)
    if supplied_ids:
        assert ids == [f"call-{city}" for city in cities]
    assert calls == ModelResponse(
        tool_calls=ToolCallsEvent([
            GeminiToolCallEvent(
                id=call_id,
                name="get_weather",
                arguments=json.dumps({"city": city}),
                thought_signature=b"sig" if i == 0 else None,
            )
            for i, (city, call_id) in enumerate(zip(cities, ids, strict=True))
        ])
    )
    [first, second] = api.requests
    initial = {"role": "user", "parts": [{"text": "Check the weather."}]}
    assert json.loads(first.content) == IsPartialDict({"contents": [initial]})
    assert json.loads(second.content) == IsPartialDict({
        "contents": [
            initial,
            {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {"id": call_id, "name": "get_weather", "args": {"city": city}},
                        **({"thoughtSignature": "c2ln"} if i == 0 else {}),
                    }
                    for i, (city, call_id) in enumerate(zip(cities, ids, strict=True))
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": call_id,
                            "name": "get_weather",
                            "response": {"result": f"{city}: sunny"},
                        }
                    }
                    for city, call_id in zip(cities, ids, strict=True)
                ],
            },
        ]
    })
