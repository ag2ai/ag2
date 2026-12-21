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
from openai.types.realtime import RealtimeSessionCreateRequestParam
from websockets.asyncio.server import ServerConnection, serve

from ag2 import MemoryStream
from ag2.context import ConversationContext
from ag2.events import AudioInterruptedEvent, BaseEvent, ModelResponse, SynthesizedAudioEvent
from ag2.live import OpenAIRealTimeConfig
from ag2.live.openai import InputConfig

PCM = b"\x00\x01"


async def _replay_reply_with_user_speech(
    connection: ServerConnection,
    *,
    status: str,
    speech_after_done: bool,
    updated_session: RealtimeSessionCreateRequestParam | None,
) -> None:
    await connection.recv()  # session.update
    if updated_session is not None:
        await connection.send(
            json.dumps({"type": "session.updated", "event_id": "evt_update", "session": updated_session})
        )
    audio = {
        "type": "response.output_audio.delta",
        "event_id": "evt_audio",
        "response_id": "resp_1",
        "item_id": "item_reply",
        "output_index": 0,
        "content_index": 0,
        "delta": base64.b64encode(PCM).decode(),
    }
    speech = {
        "type": "input_audio_buffer.speech_started",
        "event_id": "evt_speech",
        "audio_start_ms": 1000,
        "item_id": "item_user",
    }
    done = {
        "type": "response.done",
        "event_id": "evt_done",
        "response": {"id": "resp_1", "object": "realtime.response", "status": status, "output": []},
    }
    events = (audio, done, speech) if speech_after_done else (audio, speech, done)
    for event in events:
        await connection.send(json.dumps(event))
    await connection.wait_closed()


async def _playback_events(
    *,
    status: str,
    input_config: InputConfig | None = None,
    session: RealtimeSessionCreateRequestParam | None = None,
    updated_session: RealtimeSessionCreateRequestParam | None = None,
    speech_after_done: bool = False,
) -> list[BaseEvent]:
    stream = MemoryStream(persist_all=True)
    context = ConversationContext(stream=stream)
    handler = partial(
        _replay_reply_with_user_speech,
        status=status,
        speech_after_done=speech_after_done,
        updated_session=updated_session,
    )
    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        async with AsyncOpenAI(api_key="test-key", websocket_base_url=f"ws://127.0.0.1:{port}") as client:
            config = OpenAIRealTimeConfig("gpt-realtime", input=input_config, session=session, client=client)
            async with (
                asyncio.timeout(5),
                stream.get(AudioInterruptedEvent if speech_after_done else ModelResponse) as last_event,
                config.session(context, serializer=PydanticSerializer()),
            ):
                await last_event

    return await stream.history.where(SynthesizedAudioEvent | AudioInterruptedEvent).all()


@pytest.mark.asyncio
class TestOpenAIInterruption:
    async def test_user_speech_interrupts_playback(self) -> None:
        # With the default turn detection, the server cancels the reply.
        events = await _playback_events(status="cancelled")

        assert events == [SynthesizedAudioEvent(PCM), AudioInterruptedEvent()]

    async def test_speech_after_generation_interrupts_queued_playback(self) -> None:
        # Generation may finish before the speaker has played all the audio.
        events = await _playback_events(status="completed", speech_after_done=True)

        assert events == [SynthesizedAudioEvent(PCM), AudioInterruptedEvent()]

    async def test_server_vad_interrupts_by_default(self) -> None:
        input_config = InputConfig(turn_detection={"type": "server_vad"})
        events = await _playback_events(status="cancelled", input_config=input_config)

        assert events == [SynthesizedAudioEvent(PCM), AudioInterruptedEvent()]

    async def test_omitted_turn_detection_preserves_server_defaults(self) -> None:
        events = await _playback_events(status="cancelled", session={"type": "realtime", "audio": {"input": {}}})

        assert events == [SynthesizedAudioEvent(PCM), AudioInterruptedEvent()]

    async def test_explicitly_disabled_vad_ignores_speech_started(self) -> None:
        events = await _playback_events(status="completed", input_config=InputConfig(turn_detection=None))

        assert events == [SynthesizedAudioEvent(PCM)]

    @pytest.mark.parametrize("enabled", [True, False])
    async def test_server_setting_overrides_requested_interruption(self, enabled: bool) -> None:
        events = await _playback_events(
            status="cancelled" if enabled else "completed",
            input_config=InputConfig(turn_detection={"type": "server_vad", "interrupt_response": not enabled}),
            updated_session={
                "type": "realtime",
                "audio": {"input": {"turn_detection": {"type": "server_vad", "interrupt_response": enabled}}},
            },
        )

        expected: list[BaseEvent] = [SynthesizedAudioEvent(PCM)]
        if enabled:
            expected.append(AudioInterruptedEvent())
        assert events == expected

    async def test_server_can_disable_turn_detection(self) -> None:
        events = await _playback_events(
            status="completed", updated_session={"type": "realtime", "audio": {"input": {"turn_detection": None}}}
        )

        assert events == [SynthesizedAudioEvent(PCM)]

    async def test_update_without_turn_detection_keeps_interruption_enabled(self) -> None:
        events = await _playback_events(
            status="cancelled", updated_session={"type": "realtime", "audio": {"input": {}}}
        )

        assert events == [SynthesizedAudioEvent(PCM), AudioInterruptedEvent()]

    async def test_partial_session_update_preserves_interruption_setting(self) -> None:
        events = await _playback_events(
            status="completed",
            input_config=InputConfig(turn_detection={"type": "server_vad", "interrupt_response": False}),
            updated_session={"type": "realtime", "audio": {"input": {"turn_detection": {"type": "server_vad"}}}},
        )

        assert events == [SynthesizedAudioEvent(PCM)]

    async def test_session_override_disables_interruption(self) -> None:
        events = await _playback_events(
            status="completed",
            session={
                "type": "realtime",
                "audio": {"input": {"turn_detection": {"type": "server_vad", "interrupt_response": False}}},
            },
        )

        assert events == [SynthesizedAudioEvent(PCM)]

    async def test_user_speech_does_not_interrupt_when_interrupt_response_is_off(self) -> None:
        # The server lets the reply continue, so its audio must keep playing.
        input_config = InputConfig(
            turn_detection={"type": "semantic_vad", "create_response": True, "interrupt_response": False},
        )

        events = await _playback_events(status="completed", input_config=input_config)

        assert events == [SynthesizedAudioEvent(PCM)]
