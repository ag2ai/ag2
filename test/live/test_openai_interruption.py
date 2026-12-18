# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import json
from functools import partial

import pytest

pytest.importorskip("openai")
pytest.importorskip("websockets")

from fast_depends.pydantic import PydanticSerializer
from openai import AsyncOpenAI
from websockets.asyncio.server import ServerConnection, serve

from ag2 import MemoryStream
from ag2.context import ConversationContext
from ag2.events import AudioInterruptedEvent, BaseEvent, ModelResponse, SynthesizedAudioEvent
from ag2.live import OpenAIRealTimeConfig
from ag2.live.openai import InputConfig

PCM = b"\x00\x01"


async def _replay_reply_with_user_speech(connection: ServerConnection, *, status: str) -> None:
    await connection.recv()  # session.update
    for event in (
        {
            "type": "response.output_audio.delta",
            "event_id": "evt_audio",
            "response_id": "resp_1",
            "item_id": "item_reply",
            "output_index": 0,
            "content_index": 0,
            "delta": base64.b64encode(PCM).decode(),
        },
        {
            "type": "input_audio_buffer.speech_started",
            "event_id": "evt_speech",
            "audio_start_ms": 1000,
            "item_id": "item_user",
        },
        {
            "type": "response.done",
            "event_id": "evt_done",
            "response": {"id": "resp_1", "object": "realtime.response", "status": status, "output": []},
        },
    ):
        await connection.send(json.dumps(event))
    await connection.wait_closed()


async def _playback_events(*, status: str, input_config: InputConfig | None = None) -> list[BaseEvent]:
    stream = MemoryStream(persist_all=True)
    context = ConversationContext(stream=stream)
    async with serve(partial(_replay_reply_with_user_speech, status=status), "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        async with AsyncOpenAI(api_key="test-key", websocket_base_url=f"ws://127.0.0.1:{port}") as client:
            config = OpenAIRealTimeConfig("gpt-realtime", input=input_config, client=client)
            async with (
                asyncio.timeout(5),
                stream.get(ModelResponse) as reply_done,
                config.session(context, serializer=PydanticSerializer()),
            ):
                await reply_done

    return await stream.history.where(SynthesizedAudioEvent | AudioInterruptedEvent).all()


@pytest.mark.asyncio
class TestOpenAIInterruption:
    async def test_user_speech_interrupts_playback(self) -> None:
        # With the default turn detection, the server cancels the reply.
        events = await _playback_events(status="cancelled")

        assert events == [SynthesizedAudioEvent(PCM), AudioInterruptedEvent()]

    async def test_user_speech_does_not_interrupt_when_interrupt_response_is_off(self) -> None:
        # The server lets the reply continue, so its audio must keep playing.
        input_config = InputConfig(
            turn_detection={"type": "semantic_vad", "create_response": True, "interrupt_response": False},
        )

        events = await _playback_events(status="completed", input_config=input_config)

        assert events == [SynthesizedAudioEvent(PCM)]
