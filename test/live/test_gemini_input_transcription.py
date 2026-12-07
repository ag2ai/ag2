# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

pytest.importorskip("google.genai")
pytest.importorskip("websockets")

from google.genai import types as gtypes

from ag2 import MemoryStream
from ag2.events import ModelMessageChunk, ModelResponse, TranscriptionChunkEvent, TranscriptionCompletedEvent
from ag2.live import LiveAgent, gemini

from ._gemini_server import Certificate, LiveServer
from ._gemini_server import certificate as certificate

NATIVE_AUDIO_MODEL = "gemini-2.5-flash-native-audio-preview-09-2025"


def heard(text: str, *, finished: bool | None = None) -> gtypes.LiveServerContent:
    return gtypes.LiveServerContent(input_transcription=gtypes.Transcription(text=text, finished=finished))


def said(text: str) -> gtypes.LiveServerContent:
    return gtypes.LiveServerContent(output_transcription=gtypes.Transcription(text=text))


def _live_agent(server: LiveServer, stream: MemoryStream, model: str) -> LiveAgent:
    return LiveAgent(
        "assistant",
        config=gemini.RealTimeConfig(
            model,
            input=gemini.InputConfig(transcribe=True),
            client=server.client(),
        ),
        stream=stream,
    )


async def _completed_transcripts(
    certificate: Certificate,
    *content: gtypes.LiveServerContent,
    model: str = NATIVE_AUDIO_MODEL,
) -> list[str]:
    async with LiveServer(certificate, *content) as server:
        stream = MemoryStream()
        agent = _live_agent(server, stream, model)
        transcripts: list[str] = []
        stream.where(TranscriptionCompletedEvent).subscribe(lambda event: transcripts.append(event.content))

        async with asyncio.timeout(5), stream.get(ModelResponse) as turn_done, agent.run():
            await turn_done

    return transcripts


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

        assert transcripts == ["What is the weather today?", "Thanks."]

    async def test_fragments_complete_when_the_user_interrupts(self, certificate: Certificate) -> None:
        transcripts = await _completed_transcripts(
            certificate,
            heard("Tell me a story"),
            said("Once upon"),
            heard(" Stop."),
            gtypes.LiveServerContent(interrupted=True),
            gtypes.LiveServerContent(turn_complete=True),
        )

        assert transcripts == ["Tell me a story Stop."]

    async def test_fragments_complete_on_finished(self, certificate: Certificate) -> None:
        # On Vertex AI, the last fragment can carry finished before the turn completes.
        transcripts = await _completed_transcripts(
            certificate,
            heard("What is"),
            heard(" the weather", finished=True),
            said("Sunny."),
            gtypes.LiveServerContent(turn_complete=True),
        )

        assert transcripts == ["What is the weather"]

    async def test_gemini_3_transcription_is_complete_as_it_arrives(self, certificate: Certificate) -> None:
        async with LiveServer(
            certificate,
            heard("What is the weather today?"),
            said("Sunny."),
            gtypes.LiveServerContent(turn_complete=True),
        ) as server:
            stream = MemoryStream()
            agent = _live_agent(server, stream, "gemini-3.8-live")
            transcription: list[TranscriptionChunkEvent | TranscriptionCompletedEvent] = []
            stream.where(TranscriptionChunkEvent | TranscriptionCompletedEvent).subscribe(
                lambda event: transcription.append(event)
            )

            async with asyncio.timeout(5), stream.get(ModelResponse) as turn_done, agent.run():
                await turn_done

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

        assert transcripts == ["What is", "the weather today?"]

    async def test_gemini_3_5_translate_transcription_is_complete_as_it_arrives(self, certificate: Certificate) -> None:
        first = "What is the weather like in Paris today?"
        second = "Thanks. And what about tomorrow?"
        async with LiveServer(certificate) as server:
            stream = MemoryStream()
            agent = _live_agent(server, stream, "gemini-3.5-live-translate-preview")
            transcription: list[TranscriptionChunkEvent | TranscriptionCompletedEvent] = []
            stream.where(TranscriptionChunkEvent | TranscriptionCompletedEvent).subscribe(
                lambda event: transcription.append(event)
            )

            async with asyncio.timeout(5), agent.run():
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

        assert transcription == [
            TranscriptionChunkEvent(first),
            TranscriptionCompletedEvent(first),
            TranscriptionChunkEvent(second),
            TranscriptionCompletedEvent(second),
        ]
