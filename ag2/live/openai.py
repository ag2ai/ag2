# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from fast_depends.library.serializer import SerializerProto
from openai import AsyncOpenAI, Omit, omit
from openai.resources.realtime.realtime import AsyncRealtimeConnection
from openai.types.audio.speech_create_params import Voice
from openai.types.realtime import (
    AudioTranscriptionParam,
    RealtimeAudioConfigInputParam,
    RealtimeAudioConfigOutputParam,
    RealtimeAudioConfigParam,
    RealtimeAudioFormatsParam,
    RealtimeAudioInputTurnDetectionParam,
    RealtimeFunctionToolParam,
    RealtimeSessionCreateRequestParam,
    RealtimeToolChoiceConfigParam,
    RealtimeTracingConfigParam,
)
from openai.types.realtime.realtime_audio_config_input_param import NoiseReduction
from openai.types.realtime.realtime_audio_formats_param import AudioPCM
from openai.types.realtime.realtime_audio_input_turn_detection_param import SemanticVad

from ag2.context import ConversationContext
from ag2.events import (
    AudioInterruptedEvent,
    DataInput,
    ModelMessage,
    ModelMessageChunk,
    ModelResponse,
    RecordedAudioEvent,
    SynthesizedAudioEvent,
    TextInput,
    ToolCallEvent,
    ToolResultEvent,
    TranscriptionChunkEvent,
    TranscriptionCompletedEvent,
    Usage,
    UsageEvent,
)
from ag2.tools.final import FunctionToolSchema
from ag2.tools.schemas import ToolSchema

from .protocols import TTSConfig as TTSConfigProtocol
from .realtime import RealtimeConfig
from .stt import STTConfig as STTConfigProtocol
from .stt import VoiceInput, voice_to_wav_buffer

if TYPE_CHECKING:
    from openai.types.audio.speech_model import SpeechModel
    from openai.types.audio_model import AudioModel
    from openai.types.realtime.conversation_item_input_audio_transcription_completed_event import (
        UsageTranscriptTextUsageDuration,
        UsageTranscriptTextUsageTokens,
    )
    from openai.types.realtime.realtime_response_usage import RealtimeResponseUsage

    from ag2.annotations import Context


RealtimeVoice = Literal[
    "alloy",
    "ash",
    "ballad",
    "coral",
    "echo",
    "sage",
    "shimmer",
    "verse",
    "marin",
    "cedar",
]
ModelName = Literal[
    "gpt-realtime",
    "gpt-realtime-1.5",
    "gpt-realtime-2",
    "gpt-realtime-2025-08-28",
    "gpt-4o-realtime-preview-2024-10-01",
    "gpt-4o-mini-realtime-preview-2024-12-17",
    "gpt-realtime-mini",
    "gpt-realtime-mini-2025-10-06",
    "gpt-realtime-mini-2025-12-15",
    "gpt-audio-1.5",
    "gpt-audio-mini",
    "gpt-audio-mini-2025-10-06",
    "gpt-audio-mini-2025-12-15",
]


def _pcm_24khz() -> AudioPCM:
    return {"type": "audio/pcm", "rate": 24000}


def _semantic_vad() -> SemanticVad:
    return {"type": "semantic_vad", "create_response": True, "interrupt_response": True}


@dataclass(slots=True)
class AudioOutput:
    """Audio output config for the realtime session.

    Mirrors ``openai.types.realtime.RealtimeAudioConfigOutputParam``.
    """

    voice: RealtimeVoice | str = "alloy"
    format: RealtimeAudioFormatsParam = field(
        default_factory=_pcm_24khz,
    )
    speed: float = 1.0


@dataclass(slots=True)
class TextOutput:
    """Text-only output for the realtime session.

    Disables audio output; the model returns raw text via ``ModelMessageChunk``.
    """


@dataclass(slots=True)
class InputConfig:
    """Input-side audio knobs for the realtime session.

    Mirrors ``openai.types.realtime.RealtimeAudioConfigInputParam``.
    """

    format: RealtimeAudioFormatsParam = field(
        default_factory=_pcm_24khz,
    )
    transcription: AudioTranscriptionParam | None = None
    noise_reduction: NoiseReduction | None = None
    turn_detection: RealtimeAudioInputTurnDetectionParam | None = field(
        default_factory=_semantic_vad,
    )


def _resolve_client(client: AsyncOpenAI | None, api_key: str | None) -> AsyncOpenAI:
    if client is None:
        return AsyncOpenAI(api_key=api_key)
    if api_key is not None:
        raise ValueError("Pass either client or api_key, not both.")
    return client


class STTConfig(STTConfigProtocol):
    """OpenAI speech transcription; takes an ``api_key`` or a reusable ``client``."""

    def __init__(
        self,
        model: "AudioModel | str",
        *,
        client: AsyncOpenAI | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.client = _resolve_client(client, api_key)

    async def transcribe(self, voice: "VoiceInput", context: "Context") -> str:
        stream = await self.client.audio.transcriptions.create(
            model=self.model,
            file=voice_to_wav_buffer(voice),
            response_format="text",
            stream=True,
        )

        text = ""
        async for event in stream:
            if event.type == "transcript.text.delta":
                text += event.delta
                await context.send(TranscriptionChunkEvent(event.delta))

        await context.send(TranscriptionCompletedEvent(text))
        return text


class STTTranslationConfig(STTConfigProtocol):
    """OpenAI speech translation; takes an ``api_key`` or a reusable ``client``."""

    def __init__(
        self,
        model: "AudioModel | str",
        *,
        client: AsyncOpenAI | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.client = _resolve_client(client, api_key)

    async def transcribe(self, voice: "VoiceInput", context: "Context") -> str:
        result = await self.client.audio.translations.create(
            model=self.model,
            file=voice_to_wav_buffer(voice),
            response_format="text",
        )

        await context.send(TranscriptionCompletedEvent(result))
        return result


class TTSConfig(TTSConfigProtocol[bytes]):
    """OpenAI speech synthesis; takes an ``api_key`` or a reusable ``client``."""

    def __init__(
        self,
        model: "SpeechModel | str",
        *,
        client: AsyncOpenAI | None = None,
        api_key: str | None = None,
        voice: Voice = "alloy",
        speed: float | Omit = omit,
    ) -> None:
        self._client = _resolve_client(client, api_key)

        self._model = model
        self._voice = voice
        self._speed = speed

    async def synthesize(self, text: str) -> bytes:
        response = await self._client.audio.speech.create(
            model=self._model,
            voice=self._voice,
            input=text,
            speed=self._speed,
            response_format="pcm",
        )
        return await response.aread()


class RealTimeConfig(RealtimeConfig):
    """Realtime (Speech-to-Speech/S2S) config backed by OpenAI's bidirectional realtime API.

    Implements the `RealtimeConfig` protocol — call `session(...)` to open
    a connection that pumps captured audio into the API and emits transcription
    events on the supplied context.

    Takes an ``api_key`` or a reusable ``client``, not both.
    """

    def __init__(
        self,
        model: "ModelName | str",
        *,
        output: AudioOutput | TextOutput | None = None,
        input: InputConfig | None = None,
        max_output_tokens: int | Literal["inf"] | None = None,
        tool_choice: RealtimeToolChoiceConfigParam | None = None,
        tracing: RealtimeTracingConfigParam | None = None,
        session: RealtimeSessionCreateRequestParam | None = None,
        client: AsyncOpenAI | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model = model

        if output is None:
            output = AudioOutput()
        if input is None:
            input = InputConfig()

        self._session: RealtimeSessionCreateRequestParam = {"type": "realtime"}
        if max_output_tokens is not None:
            self._session["max_output_tokens"] = max_output_tokens
        if tool_choice is not None:
            self._session["tool_choice"] = tool_choice
        if tracing is not None:
            self._session["tracing"] = tracing

        audio_config: RealtimeAudioConfigParam = {}

        modality: Literal["text", "audio"]
        if isinstance(output, AudioOutput):
            modality = "audio"
            audio_config["output"] = RealtimeAudioConfigOutputParam(
                voice=output.voice,
                format=output.format,
                speed=output.speed,
            )
        else:
            modality = "text"

        input_param: RealtimeAudioConfigInputParam = {
            "format": input.format,
            "turn_detection": input.turn_detection,
        }
        if input.transcription is not None:
            input_param["transcription"] = input.transcription
        if input.noise_reduction is not None:
            input_param["noise_reduction"] = input.noise_reduction
        audio_config["input"] = input_param

        self._session["audio"] = audio_config
        self._session["output_modalities"] = [modality]

        self._session_overrides: RealtimeSessionCreateRequestParam = session or {"type": "realtime"}

        self.client = _resolve_client(client, api_key)

    def _build_session(
        self,
        *,
        instructions: Iterable[str] = (),
        tools: Iterable[ToolSchema] = (),
    ) -> RealtimeSessionCreateRequestParam:
        overlay: RealtimeSessionCreateRequestParam = {"type": "realtime"}
        if instructions:
            overlay["instructions"] = "\n".join(instructions)
        if tools:
            overlay["tools"] = [_tool_schema_to_session_tool(t) for t in tools]
        return self._session | overlay | self._session_overrides

    @asynccontextmanager
    async def session(
        self,
        context: ConversationContext,
        *,
        instructions: Iterable[str] = (),
        tools: Iterable[ToolSchema] = (),
        serializer: SerializerProto,
    ) -> AsyncGenerator[None]:
        final_session = self._build_session(instructions=instructions, tools=tools)
        audio = final_session.get("audio")
        audio_input = audio.get("input") if audio else None
        transcription = audio_input.get("transcription") if audio_input else None
        transcription_model = transcription.get("model") if transcription else None
        # Use the requested policy until session.updated confirms the server settings.
        interrupt_on_speech = True
        if audio_input and "turn_detection" in audio_input:
            turn_detection = audio_input["turn_detection"]
            interrupt_on_speech = turn_detection is not None and turn_detection.get("interrupt_response", True)

        async with self.client.realtime.connect(model=self.model) as conn:
            await conn.session.update(session=final_session)

            async def _pump_audio(event: RecordedAudioEvent) -> None:
                await conn.input_audio_buffer.append(audio=base64.b64encode(event.content).decode())

            async def _forward_tool_result(event: ToolResultEvent) -> None:
                await _send_tool_result(conn, event, serializer)

            with (
                context.stream.where(RecordedAudioEvent).sub_scope(_pump_audio),
                context.stream.where(ToolResultEvent).sub_scope(_forward_tool_result),
            ):
                recv_task = asyncio.create_task(
                    _pump_events(
                        conn,
                        context,
                        self.model,
                        transcription_model=transcription_model,
                        interrupt_on_speech=interrupt_on_speech,
                    )
                )

                try:
                    yield

                finally:
                    recv_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await recv_task


def _tool_schema_to_session_tool(t: ToolSchema) -> RealtimeFunctionToolParam:
    if isinstance(t, FunctionToolSchema):
        return RealtimeFunctionToolParam(
            type="function",
            name=t.function.name,
            description=t.function.description,
            parameters=t.function.parameters,
        )
    raise NotImplementedError(f"OpenAI realtime does not support tool type {t.type!r}")


async def _send_tool_result(
    conn: AsyncRealtimeConnection,
    event: ToolResultEvent,
    serializer: SerializerProto,
) -> None:
    if event.outer_call_id is not None:
        return
    chunks: list[str] = []
    for part in event.result.parts:
        if isinstance(part, TextInput):
            chunks.append(part.content)
        elif isinstance(part, DataInput):
            chunks.append(serializer.encode(part.data).decode())
        else:
            chunks.append(str(part))

    await conn.conversation.item.create(
        item={
            "type": "function_call_output",
            "call_id": event.parent_id,
            "output": "\n".join(chunks),
        },
    )
    await conn.response.create()


def normalize_realtime_usage(usage: "RealtimeResponseUsage | None") -> Usage:
    if usage is None:
        return Usage()
    input_details = usage.input_token_details
    return Usage(
        prompt_tokens=usage.input_tokens,
        completion_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
        cache_read_input_tokens=input_details.cached_tokens if input_details else None,
    )


def _normalize_transcription_usage(
    usage: "UsageTranscriptTextUsageTokens | UsageTranscriptTextUsageDuration | None",
) -> Usage:
    """Map input-audio transcription usage to ``Usage``.

    Token-billed transcriptions carry input/output/total tokens, billed at
    the ASR rate separately from the response usage in ``response.done`` —
    they are not part of it, so they get their own ``UsageEvent``.
    Duration-billed transcriptions only carry seconds, which ``Usage`` has
    no field for, so they report nothing here.
    """
    if usage is None or usage.type != "tokens":
        return Usage()
    return Usage(
        prompt_tokens=usage.input_tokens,
        completion_tokens=usage.output_tokens,
        total_tokens=max(usage.total_tokens, usage.input_tokens + usage.output_tokens),
    )


async def _pump_events(
    conn: AsyncRealtimeConnection,
    context: ConversationContext,
    model: str,
    *,
    transcription_model: str | None,
    interrupt_on_speech: bool,
) -> None:
    text = ""
    async for event in conn:
        if event.type == "session.updated" and event.session.type == "realtime":
            audio = event.session.audio
            audio_input = audio.input if audio else None
            # A missing field leaves the policy unchanged; explicit null disables VAD.
            if audio_input is not None and "turn_detection" in audio_input.model_fields_set:
                turn_detection = audio_input.turn_detection
                if turn_detection is None:
                    interrupt_on_speech = False
                elif turn_detection.interrupt_response is not None:
                    interrupt_on_speech = turn_detection.interrupt_response
        elif event.type == "conversation.item.input_audio_transcription.delta":
            if event.delta is not None:
                await context.send(TranscriptionChunkEvent(event.delta))
        elif event.type == "conversation.item.input_audio_transcription.completed":
            usage = _normalize_transcription_usage(getattr(event, "usage", None))
            if usage:
                await context.send(
                    UsageEvent(usage, kind="transcription", model=transcription_model, provider="openai"),
                )
            await context.send(TranscriptionCompletedEvent(event.transcript))
        elif event.type == "input_audio_buffer.speech_started" and interrupt_on_speech:
            # The user started talking. The server stops a reply in progress,
            # but audio it already sent may still be queued in the player.
            await context.send(AudioInterruptedEvent())
        elif event.type == "response.output_audio.delta":
            await context.send(SynthesizedAudioEvent(base64.b64decode(event.delta)))
        elif (
            # voice + text output
            event.type == "response.output_audio_transcript.delta"
            or
            # raw text output
            event.type == "response.output_text.delta"
        ):
            text += event.delta
            await context.send(ModelMessageChunk(event.delta))
        elif event.type == "response.output_item.done":
            item = event.item
            if item.type == "function_call" and item.call_id and item.name:
                await context.send(
                    ToolCallEvent(
                        id=item.call_id,
                        name=item.name,
                        arguments=item.arguments or "{}",
                    ),
                )
        elif event.type == "response.done":
            # done event emits after all text and audio chunks are emitted
            # so, we can emit the final message and usage here
            # without `response.text.done` event processing
            usage = normalize_realtime_usage(event.response.usage)
            if usage:
                await context.send(
                    UsageEvent(usage, kind="model_call", model=model, provider="openai"),
                )
            await context.send(
                ModelResponse(
                    # text always none for audio output
                    message=ModelMessage(text) if text else None,
                    usage=usage,
                    model=model,
                    provider="openai",
                )
            )
            text = ""
