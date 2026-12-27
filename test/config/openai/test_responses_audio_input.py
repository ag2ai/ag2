# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise the OpenAI SDK's request serializer through its HTTP transport."""

import json
from pathlib import Path

import httpx2
import pytest
from dirty_equals import IsPartialDict

from ag2 import Agent, AudioInput
from ag2.config import OpenAIConfig
from ag2.events import BinaryInput, UrlInput
from ag2.exceptions import UnsupportedInputError
from ag2.tools import ToolResult, tool

from ._helpers import MockAPI, message, response, sse, text_delta


def _reply(text: str, streaming: bool) -> httpx2.Response:
    payload = response(message(text))
    if streaming:
        return sse([text_delta(text), {"type": "response.completed", "sequence_number": 2, "response": payload}])
    return httpx2.Response(200, json=payload)


@tool(description="Return the recorded meeting.")
def load_recording(as_binary: bool) -> ToolResult:
    if as_binary:
        return ToolResult(BinaryInput(b"RIFF", media_type="audio/wav"))
    return ToolResult(AudioInput(data=b"RIFF", media_type="audio/wav"))


@pytest.mark.asyncio
class TestResponsesAudioInput:
    @pytest.mark.parametrize("streaming", [False, True])
    async def test_preserves_order_and_replays_on_follow_up(self, tmp_path: Path, streaming: bool) -> None:
        recording = tmp_path / "meeting.mp3"
        recording.write_bytes(b"ID3")
        api = MockAPI(_reply("summary", streaming), _reply("action items", streaming))
        async with api.client() as http:
            agent = Agent(
                "notes", config=OpenAIConfig(model="audio-model", api_key="test", streaming=streaming, http_client=http)
            )
            reply = await agent.ask(
                "Summarize",
                AudioInput(data=b"RIFF", media_type="audio/wav"),
                "then compare",
                AudioInput(path=recording),
            )
            recording.unlink()
            follow_up = await reply.ask("What are the action items?")

        assert (reply.body, follow_up.body) == ("summary", "action items")
        assert [(r.method, r.url.path) for r in api.requests] == [("POST", "/v1/responses")] * 2

        user_input = [
            {"role": "user", "content": [{"type": "input_text", "text": "Summarize"}]},
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_audio", "audio_url": "data:audio/wav;base64,UklGRg=="}],
            },
            {"role": "user", "content": [{"type": "input_text", "text": "then compare"}]},
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_audio", "audio_url": "data:audio/mpeg;base64,SUQz"}],
            },
        ]
        assert api.bodies == [
            IsPartialDict({"stream": streaming, "input": user_input}),
            IsPartialDict({
                "stream": streaming,
                "input": [
                    *user_input,
                    {"role": "assistant", "content": "summary"},
                    {"role": "user", "content": [{"type": "input_text", "text": "What are the action items?"}]},
                ],
            }),
        ]

    @pytest.mark.parametrize(
        "audio",
        [
            pytest.param(AudioInput(data=b"OggS", media_type="audio/ogg"), id="unsupported-format"),
            pytest.param(BinaryInput(b"OggS", media_type="audio/ogg"), id="generic-binary-audio"),
            pytest.param(AudioInput("https://example.com/meeting.wav"), id="remote-url"),
        ],
    )
    async def test_unsupported_user_audio_does_not_reach_responses(self, audio: BinaryInput | UrlInput) -> None:
        api = MockAPI()
        async with api.client() as http:
            agent = Agent("notes", config=OpenAIConfig(model="audio-model", api_key="test", http_client=http))

            with pytest.raises(UnsupportedInputError, match="openai-responses"):
                await agent.ask("Summarize", audio)

        assert api.requests == []

    @pytest.mark.parametrize("as_binary", [False, True])
    async def test_tool_result_audio_does_not_reach_responses(self, as_binary: bool) -> None:
        call = {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "load_recording",
            "arguments": json.dumps({"as_binary": as_binary}),
        }
        api = MockAPI(httpx2.Response(200, json=response(call)))
        async with api.client() as http:
            agent = Agent(
                "notes",
                config=OpenAIConfig(model="audio-model", api_key="test", http_client=http),
                tools=[load_recording],
            )

            with pytest.raises(UnsupportedInputError, match="BinaryInput.*openai-responses"):
                await agent.ask("Summarize the recording")

        assert api.body == IsPartialDict({
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "Summarize the recording"}]}]
        })
