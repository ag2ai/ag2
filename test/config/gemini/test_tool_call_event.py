# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Any

from fast_depends.pydantic import PydanticSerializer
from google.genai import types

from ag2.config.gemini.events import GeminiToolCallEvent
from ag2.config.gemini.mappers import convert_messages
from ag2.events import ModelResponse, ToolCallsEvent


def _decode_gemini_calls(data: list[dict[str, Any]]) -> list[GeminiToolCallEvent]:
    return [GeminiToolCallEvent.from_dict(call) for call in data]


def _decode_gemini_tool_calls(data: dict[str, Any]) -> ToolCallsEvent:
    return ToolCallsEvent.from_dict(data, field_decoders={"calls": _decode_gemini_calls})


def test_thought_signature_round_trip() -> None:
    sig = b"\x12\x34\n\x32\x01\x0c\x39\xd6\xc7\xa3"
    event = GeminiToolCallEvent(
        id="call-1",
        name="get_weather",
        arguments='{"city": "Paris"}',
        thought_signature=sig,
    )

    restored = GeminiToolCallEvent.from_dict(json.loads(json.dumps(event.to_dict())))

    assert restored == event


def test_field_decoder_restores_thought_signature_for_replay() -> None:
    sig = b"\x12\x34\n\x32\x01\x0c\x39\xd6\xc7\xa3"
    call = GeminiToolCallEvent(
        id="call-1",
        name="get_weather",
        arguments='{"city": "Paris"}',
        thought_signature=sig,
    )
    response = ModelResponse(tool_calls=ToolCallsEvent([call]))
    payload = json.loads(json.dumps(response.to_dict()))

    restored = ModelResponse.from_dict(payload, field_decoders={"tool_calls": _decode_gemini_tool_calls})

    assert restored == response
    assert convert_messages([restored], PydanticSerializer()) == [
        types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(id="call-1", name="get_weather", args={"city": "Paris"}),
                    thought_signature=sig,
                ),
            ],
        ),
    ]


def test_thought_signature_defaults_to_none() -> None:
    event = GeminiToolCallEvent(id="call-1", name="get_weather", arguments="{}")

    assert event.thought_signature is None
