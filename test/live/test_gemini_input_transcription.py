# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import threading
from contextlib import AbstractAsyncContextManager
from typing import Any

import pytest

pytest.importorskip("google.genai")
pytest.importorskip("websockets")

from fast_depends.pydantic import PydanticSerializer
from google.genai import types as gtypes

from ag2 import MemoryStream
from ag2.context import ConversationContext
from ag2.events import (
    AudioInterruptedEvent,
    ModelMessage,
    ModelMessageChunk,
    ModelResponse,
    SynthesizedAudioEvent,
    TranscriptionChunkEvent,
    TranscriptionCompletedEvent,
)
from ag2.live import SoundDevicePlayer, gemini

from ._gemini_server import Certificate, LiveServer
from ._gemini_server import certificate as certificate

NATIVE_AUDIO_MODEL = "gemini-2.5-flash-native-audio-preview-09-2025"


def heard(text: str, *, finished: bool | None = None) -> gtypes.LiveServerContent:
    return gtypes.LiveServerContent(input_transcription=gtypes.Transcription(text=text, finished=finished))


def said(text: str) -> gtypes.LiveServerContent:
    return gtypes.LiveServerContent(output_transcription=gtypes.Transcription(text=text))


def _gemini_session(
    server: LiveServer,
    context: ConversationContext,
    model: str,
    *,
    transcribe: bool = False,
) -> AbstractAsyncContextManager[None]:
    config = gemini.RealTimeConfig(model, input=gemini.InputConfig(transcribe=transcribe), client=server.client())
    return config.session(context, serializer=PydanticSerializer())


async def _completed_transcripts(
    certificate: Certificate,
    *content: gtypes.LiveServerContent,
    model: str = NATIVE_AUDIO_MODEL,
) -> list[TranscriptionCompletedEvent]:
    stream = MemoryStream(persist_all=True)
    context = ConversationContext(stream=stream)
    async with (
        LiveServer(certificate, *content) as server,
        asyncio.timeout(5),
        stream.get(ModelResponse) as turn_done,
        _gemini_session(server, context, model, transcribe=True),
    ):
        await turn_done

    return await stream.history.where(TranscriptionCompletedEvent).all()


@pytest.mark.asyncio
class TestGeminiInputTranscription:
    async def test_fragments_complete_when_the_generation_completes(self, certificate: Certificate) -> None:
        # Before Gemini 3, the Gemini API can send fragments without marking the last one finished.
        transcripts = await _completed_transcripts(
            certificate,
            heard(" What is"),
            heard(" the weather"),
            heard(" today?"),
            said("Sunny."),
            gtypes.LiveServerContent(generation_complete=True),
            heard(" Thanks."),
            gtypes.LiveServerContent(turn_complete=True),
        )

        assert transcripts == [
            TranscriptionCompletedEvent("What is the weather today?"),
            TranscriptionCompletedEvent("Thanks."),
        ]

    async def test_fragments_complete_when_the_user_interrupts(self, certificate: Certificate) -> None:
        transcripts = await _completed_transcripts(
            certificate,
            heard("Tell me a story"),
            said("Once upon"),
            heard(" Stop."),
            gtypes.LiveServerContent(interrupted=True),
            gtypes.LiveServerContent(turn_complete=True),
        )

        assert transcripts == [TranscriptionCompletedEvent("Tell me a story Stop.")]

    async def test_fragments_complete_on_finished(self, certificate: Certificate) -> None:
        # On Vertex AI, the last fragment can carry finished before the turn completes.
        transcripts = await _completed_transcripts(
            certificate,
            heard("What is"),
            heard(" the weather", finished=True),
            said("Sunny."),
            gtypes.LiveServerContent(turn_complete=True),
        )

        assert transcripts == [TranscriptionCompletedEvent("What is the weather")]

    async def test_gemini_3_transcription_is_complete_as_it_arrives(self, certificate: Certificate) -> None:
        stream = MemoryStream(persist_all=True)
        context = ConversationContext(stream=stream)
        async with (
            LiveServer(
                certificate,
                heard("What is the weather today?"),
                said("Sunny."),
                gtypes.LiveServerContent(turn_complete=True),
            ) as server,
            asyncio.timeout(5),
            stream.get(ModelResponse) as turn_done,
            _gemini_session(server, context, "gemini-3.8-live", transcribe=True),
        ):
            await turn_done

        transcription = await stream.history.where(TranscriptionChunkEvent | TranscriptionCompletedEvent).all()
        assert transcription == [
            TranscriptionChunkEvent("What is the weather today?"),
            TranscriptionCompletedEvent("What is the weather today?"),
        ]

    async def test_gemini_3_model_resource_name_is_complete_as_it_arrives(self, certificate: Certificate) -> None:
        transcripts = await _completed_transcripts(
            certificate,
            heard("What is"),
            heard(" the weather today?"),
            gtypes.LiveServerContent(turn_complete=True),
            model="models/gemini-3.8-live",
        )

        assert transcripts == [
            TranscriptionCompletedEvent("What is"),
            TranscriptionCompletedEvent("the weather today?"),
        ]

    @pytest.mark.parametrize("model", ["gemini-4-live", "gemini-4-live-translate", "gemini-live-1"])
    async def test_newer_model_transcription_is_complete_as_it_arrives(
        self, certificate: Certificate, model: str
    ) -> None:
        transcripts = await _completed_transcripts(
            certificate,
            heard("Hello."),
            heard("What is the weather today?"),
            said("Sunny."),
            gtypes.LiveServerContent(turn_complete=True),
            model=model,
        )

        assert transcripts == [
            TranscriptionCompletedEvent("Hello."),
            TranscriptionCompletedEvent("What is the weather today?"),
        ]

    @pytest.mark.parametrize("model", ["gemini-2.0-flash-live-001", "gemini-live-2.5-flash-native-audio"])
    async def test_gemini_2_live_name_fragments_are_joined(self, certificate: Certificate, model: str) -> None:
        # Gemini 2.x Live names carry the version first or after `live`.
        transcripts = await _completed_transcripts(
            certificate,
            heard("What is"),
            heard(" the weather today?"),
            gtypes.LiveServerContent(turn_complete=True),
            model=model,
        )

        assert transcripts == [TranscriptionCompletedEvent("What is the weather today?")]

    async def test_gemini_3_5_translate_transcription_is_complete_as_it_arrives(self, certificate: Certificate) -> None:
        first = "What is the weather like in Paris today?"
        second = "Thanks. And what about tomorrow?"
        stream = MemoryStream(persist_all=True)
        context = ConversationContext(stream=stream)
        async with (
            LiveServer(certificate) as server,
            asyncio.timeout(5),
            _gemini_session(server, context, "gemini-3.5-live-translate-preview", transcribe=True),
        ):
            for text in (first, second):
                # The API sends an empty transcription after each utterance.
                # Wait for completion before sending it.
                async with stream.get(TranscriptionCompletedEvent) as completed:
                    await server.send(heard(text))
                    await completed
                await server.send(gtypes.LiveServerContent(input_transcription=gtypes.Transcription()))

            # The next output chunk confirms the last empty transcription was processed.
            async with stream.get(ModelMessageChunk) as processed:
                await server.send(said("Translated speech."))
                await processed

        transcription = await stream.history.where(TranscriptionChunkEvent | TranscriptionCompletedEvent).all()
        assert transcription == [
            TranscriptionChunkEvent(first),
            TranscriptionCompletedEvent(first),
            TranscriptionChunkEvent(second),
            TranscriptionCompletedEvent(second),
        ]


def audio(pcm: bytes, *, interrupted: bool | None = None) -> gtypes.LiveServerContent:
    return gtypes.LiveServerContent(
        model_turn=gtypes.Content(parts=[gtypes.Part(inline_data=gtypes.Blob(data=pcm))]),
        interrupted=interrupted,
    )


class BlockingOutput:
    """Hold the first write so subsequent audio queues up without an audio device."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release_first_write = threading.Event()
        self.writes: list[bytes] = []

    def __enter__(self) -> "BlockingOutput":
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    def write(self, data: Any) -> None:
        self.writes.append(data.tobytes())
        if len(self.writes) == 1:
            self.started.set()
            assert self.release_first_write.wait(10), "First audio write was not released"


@pytest.fixture
def require_sound_device() -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("sounddevice")


@pytest.mark.asyncio
class TestGeminiInterruption:
    async def test_interrupted_reply_emits_interruption_after_audio(self, certificate: Certificate) -> None:
        stream = MemoryStream(persist_all=True)
        context = ConversationContext(stream=stream)
        pcm = b"\x00\x01"
        async with (
            LiveServer(
                certificate,
                said("The weather in"),
                audio(pcm),
                gtypes.LiveServerContent(interrupted=True),
                gtypes.LiveServerContent(turn_complete=True),
            ) as server,
            asyncio.timeout(5),
            stream.get(ModelResponse) as turn_done,
            _gemini_session(server, context, "gemini-3.8-live"),
        ):
            await turn_done

        observed_events = await stream.history.where(
            ModelMessageChunk | SynthesizedAudioEvent | AudioInterruptedEvent | ModelResponse
        ).all()
        assert observed_events == [
            ModelMessageChunk("The weather in"),
            SynthesizedAudioEvent(pcm),
            AudioInterruptedEvent(),
            ModelResponse(ModelMessage("The weather in")),
        ]

    @pytest.mark.usefixtures("require_sound_device")
    async def test_interrupted_reply_drops_queued_playback(
        self, certificate: Certificate, context: ConversationContext
    ) -> None:
        first, queued, last = b"\x01\x00", b"\x02\x00", b"\x03\x00"
        output = BlockingOutput()
        async with (
            LiveServer(certificate, audio(first)) as server,
            SoundDevicePlayer(context=context, output_stream=output),
        ):
            try:
                async with (
                    asyncio.timeout(5),
                    context.stream.get(ModelResponse) as turn_done,
                    _gemini_session(server, context, "gemini-3.8-live"),
                ):
                    assert await asyncio.to_thread(output.started.wait, 3), "First audio write did not start"
                    await server.send(audio(queued))
                    await server.send(audio(last, interrupted=True))
                    await server.send(gtypes.LiveServerContent(turn_complete=True))
                    await turn_done
            finally:
                output.release_first_write.set()

        assert output.writes == [first]
