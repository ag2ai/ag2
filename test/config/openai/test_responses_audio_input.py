# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise the OpenAI SDK's request serializer through its HTTP transport."""

import json
from functools import partial
from pathlib import Path
from typing import Any

import httpx2
import pytest

from ag2 import Agent, AudioInput
from ag2.config import OpenAIConfig
from ag2.events import BinaryInput, UrlInput
from ag2.exceptions import UnsupportedInputError
from ag2.tools import ToolResult, tool

from ._helpers import message, response, sse


def _respond(
    request: httpx2.Request,
    *,
    bodies: list[dict[str, Any]],
    turns: list[dict[str, Any]],
) -> httpx2.Response:
    assert (request.method, request.url.path) == ("POST", "/v1/responses")
    body = json.loads(request.content)
    payload = turns[len(bodies)]
    bodies.append(body)
    if body.get("stream"):
        item = payload["output"][0]
        events = [
            {
                "type": "response.output_text.delta",
                "sequence_number": 0,
                "item_id": item["id"],
                "output_index": 0,
                "content_index": 0,
                "delta": item["content"][0]["text"],
                "logprobs": [],
            },
            {"type": "response.completed", "sequence_number": 1, "response": payload},
        ]
        return httpx2.Response(200, content=sse(events), headers={"content-type": "text/event-stream"})
    return httpx2.Response(200, json=payload)


def _client(bodies: list[dict[str, Any]], *turns: dict[str, Any]) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.MockTransport(partial(_respond, bodies=bodies, turns=list(turns))))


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
        bodies: list[dict[str, Any]] = []
        async with _client(bodies, response(message("summary")), response(message("action items"))) as http:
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
            await reply.ask("What are the action items?")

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
        first, follow_up = bodies
        assert first["stream"] is streaming
        assert follow_up["stream"] is streaming
        assert first["input"] == user_input
        assert follow_up["input"] == [
            *user_input,
            {"role": "assistant", "content": "summary"},
            {"role": "user", "content": [{"type": "input_text", "text": "What are the action items?"}]},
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
        bodies: list[dict[str, Any]] = []
        async with _client(bodies, response(message("unexpected"))) as http:
            agent = Agent("notes", config=OpenAIConfig(model="audio-model", api_key="test", http_client=http))

            with pytest.raises(UnsupportedInputError, match="openai-responses"):
                await agent.ask("Summarize", audio)

        assert bodies == []

    @pytest.mark.parametrize("as_binary", [False, True])
    async def test_tool_result_audio_does_not_reach_responses(self, as_binary: bool) -> None:
        call = {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "load_recording",
            "arguments": json.dumps({"as_binary": as_binary}),
        }
        bodies: list[dict[str, Any]] = []
        async with _client(bodies, response(call), response(message("unexpected"))) as http:
            agent = Agent(
                "notes",
                config=OpenAIConfig(model="audio-model", api_key="test", http_client=http),
                tools=[load_recording],
            )

            with pytest.raises(UnsupportedInputError, match="BinaryInput.*openai-responses"):
                await agent.ask("Summarize the recording")

        assert len(bodies) == 1
