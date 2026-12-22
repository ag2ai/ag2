# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from os import getenv
from typing import Any, Literal

from fast_depends.library.serializer import SerializerProto
from google.genai import Client
from google.genai import types as gtypes
from google.genai.live import AsyncSession

from ag2.context import ConversationContext
from ag2.events import (
    AudioInterruptedEvent,
    DataInput,
    ModelMessage,
    ModelMessageChunk,
    ModelReasoning,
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

from .realtime import RealtimeConfig

# Gemini Live audio I/O is fixed by the API contract:
# input is 16-bit PCM @ 16kHz, output is 16-bit PCM @ 24kHz, both little-endian.
INPUT_SAMPLE_RATE = 16_000
OUTPUT_SAMPLE_RATE = 24_000
INPUT_MIME_TYPE = f"audio/pcm;rate={INPUT_SAMPLE_RATE}"


LiveVoice = Literal[
    "Aoede",
    "Charon",
    "Fenrir",
    "Kore",
    "Leda",
    "Orus",
    "Puck",
    "Zephyr",
]
ModelName = Literal[
    "gemini-live-1",
    "gemini-4-live",
    "gemini-3.8-live",
    "gemini-3.8-live-extended-thinking",
]


@dataclass(slots=True)
class AudioOutput:
    """Audio output config for the Gemini live session.

    Mirrors a subset of ``google.genai.types.SpeechConfig``. Selecting
    ``AudioOutput`` opts the session into the ``AUDIO`` response modality
    and enables ``output_audio_transcription`` so the assistant's spoken
    response is also surfaced as ``ModelMessageChunk`` events.
    """

    voice: "LiveVoice | str" = "Kore"
    language_code: str | None = None


@dataclass(slots=True)
class TextOutput:
    """Text-only output for the Gemini live session.

    Selects the ``TEXT`` modality; the model returns raw text via
    ``ModelMessageChunk`` events with no audio playback.

    ``gemini-3.8-live`` accepts only the ``AUDIO`` modality; use
    ``AudioOutput`` there and read the text from its transcription.
    """


@dataclass(slots=True)
class InputConfig:
    """Input-side audio knobs for the Gemini live session.

    Set ``transcribe=True`` to receive the user's speech as
    ``TranscriptionChunkEvent`` / ``TranscriptionCompletedEvent`` events.
    """

    transcribe: bool = False
    transcription_languages: list[str] | None = None
    automatic_activity_detection: gtypes.AutomaticActivityDetectionDict | None = None
    activity_handling: gtypes.ActivityHandling | None = None
    turn_coverage: gtypes.TurnCoverage | None = None


class RealTimeConfig(RealtimeConfig):
    """Realtime config backed by Gemini's bidirectional Live API.

    Implements the `RealtimeConfig` protocol — call `session(...)` to
    open a websocket connection that pumps captured audio into the API
    and emits transcription, audio, and tool-call events on the supplied
    context. Tool calls run concurrently without pausing reads. A provider
    response may end before its tool calls do; closing the session cancels
    pending tool tasks.
    """

    def __init__(
        self,
        model: "ModelName | str",
        *,
        output: AudioOutput | TextOutput | None = None,
        input: InputConfig | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        config: gtypes.LiveConnectConfigDict | None = None,
        client: Client | None = None,
    ) -> None:
        self.model = model

        if output is None:
            output = AudioOutput()
        if input is None:
            input = InputConfig()

        base: gtypes.LiveConnectConfigDict = {}
        if temperature is not None:
            base["temperature"] = temperature
        if max_output_tokens is not None:
            base["max_output_tokens"] = max_output_tokens

        if isinstance(output, AudioOutput):
            base["response_modalities"] = [gtypes.Modality.AUDIO]
            speech: gtypes.SpeechConfigDict = {
                "voice_config": {"prebuilt_voice_config": {"voice_name": output.voice}},
            }
            if output.language_code is not None:
                speech["language_code"] = output.language_code
            base["speech_config"] = speech
            # Surface assistant text alongside the audio so observers can
            # consume `ModelMessageChunk` without parsing audio bytes.
            base["output_audio_transcription"] = {}
        else:
            base["response_modalities"] = [gtypes.Modality.TEXT]

        if input.transcribe:
            input_tx: gtypes.AudioTranscriptionConfigDict = {}
            if input.transcription_languages is not None:
                input_tx["language_codes"] = list(input.transcription_languages)
            base["input_audio_transcription"] = input_tx

        realtime: gtypes.RealtimeInputConfigDict = {}
        if input.automatic_activity_detection is not None:
            realtime["automatic_activity_detection"] = input.automatic_activity_detection
        if input.activity_handling is not None:
            realtime["activity_handling"] = input.activity_handling
        if input.turn_coverage is not None:
            realtime["turn_coverage"] = input.turn_coverage
        if realtime:
            base["realtime_input_config"] = realtime

        self._config: gtypes.LiveConnectConfigDict = base
        self._config_overrides: gtypes.LiveConnectConfigDict = config or {}

        self._default_api_version: str | None = None
        if client is not None:
            self.client = client
        else:
            self.client = Client()
            if not self.client.vertexai and not getenv("GOOGLE_GENAI_API_VERSION"):
                # The Developer API serves Live on v1beta, not the SDK's default v1.
                self._default_api_version = "v1beta"

    def _build_session(
        self,
        *,
        instructions: Iterable[str] = (),
        tools: Iterable[ToolSchema] = (),
    ) -> gtypes.LiveConnectConfigDict:
        overlay: gtypes.LiveConnectConfigDict = {}
        joined = "\n".join(instructions)
        if joined:
            overlay["system_instruction"] = joined
        function_decls = [_tool_schema_to_function_declaration(t) for t in tools]
        if function_decls:
            overlay["tools"] = [{"function_declarations": function_decls}]
        config: gtypes.LiveConnectConfigDict = {**self._config, **overlay, **self._config_overrides}
        if self._default_api_version is not None:
            http_options = config.get("http_options") or {}
            if http_options.get("api_version") is None:
                config["http_options"] = {**http_options, "api_version": self._default_api_version}
        return config

    @asynccontextmanager
    async def session(
        self,
        context: ConversationContext,
        *,
        instructions: Iterable[str] = (),
        tools: Iterable[ToolSchema] = (),
        serializer: SerializerProto,
    ) -> AsyncGenerator[None]:
        final_config = self._build_session(instructions=instructions, tools=tools)

        async with self.client.aio.live.connect(model=self.model, config=final_config) as session:

            async def _pump_audio(event: RecordedAudioEvent) -> None:
                await session.send_realtime_input(
                    audio=gtypes.Blob(data=event.content, mime_type=INPUT_MIME_TYPE),
                )

            async def _forward_tool_result(event: ToolResultEvent) -> None:
                await _send_tool_result(session, event, serializer)

            with (
                context.stream.where(RecordedAudioEvent).sub_scope(_pump_audio),
                context.stream.where(ToolResultEvent).sub_scope(_forward_tool_result),
            ):
                recv_task = asyncio.create_task(_pump_events(session, context, self.model))

                try:
                    yield

                finally:
                    recv_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await recv_task


def _tool_schema_to_function_declaration(t: ToolSchema) -> gtypes.FunctionDeclarationDict:
    if isinstance(t, FunctionToolSchema):
        return {
            "name": t.function.name,
            "description": t.function.description,
            "parameters_json_schema": _ensure_object_schema(t.function.parameters),
        }
    raise NotImplementedError(f"Gemini Live does not support tool type {t.type!r}")


def _ensure_object_schema(params: dict[str, Any] | None) -> dict[str, Any]:
    raw_type = str((params or {}).get("type", "")).lower()
    if not params or raw_type in ("null", "none", ""):
        return {"type": "object", "properties": {}}
    return params


async def _send_tool_result(
    session: AsyncSession,
    event: ToolResultEvent,
    serializer: SerializerProto,
) -> None:
    chunks: list[str] = []
    for part in event.result.parts:
        if isinstance(part, TextInput):
            chunks.append(part.content)
        elif isinstance(part, DataInput):
            chunks.append(serializer.encode(part.data).decode())
        else:
            chunks.append(str(part))

    await session.send_tool_response(
        function_responses=gtypes.FunctionResponse(
            id=event.parent_id,
            name=event.name,
            response={"result": "\n".join(chunks)},
        ),
    )


def normalize_realtime_usage(metadata: "gtypes.UsageMetadata | None") -> Usage:
    if metadata is None:
        return Usage()
    thinking = metadata.thoughts_token_count
    completion = metadata.response_token_count
    total = metadata.total_token_count
    if thinking:
        # The Live API reports thoughts beside the response, as the batch API
        # reports them beside the candidates; completion includes both, with
        # thinking_tokens retained as the reasoning breakdown. A reported total
        # that leaves the thoughts out is raised to prompt plus completion (ADR 0036).
        completion = (completion or 0) + thinking
        total = max(total or 0, (metadata.prompt_token_count or 0) + completion)
    return Usage(
        prompt_tokens=metadata.prompt_token_count,
        completion_tokens=completion,
        total_tokens=total,
        cache_read_input_tokens=metadata.cached_content_token_count,
        thinking_tokens=thinking,
    )


async def _pump_events(
    session: AsyncSession,
    context: ConversationContext,
    model: str,
) -> None:
    # Keep tool dispatch scoped to the receive task, so shutdown cancels and
    # joins the calls before the session unsubscribes or closes the socket.
    try:
        async with asyncio.TaskGroup() as tool_tasks:
            await _receive_events(session, context, model, tool_tasks)
    except ExceptionGroup as group:
        # The task group wraps even a lone error, such as the SDK's `APIError` when
        # the connection closes. Unwrap it, so callers can catch it by its type.
        error = group.exceptions[0] if len(group.exceptions) == 1 else group
    else:
        return
    # Raising outside the handler keeps the error's own `__context__`.
    raise error


async def _receive_events(
    session: AsyncSession,
    context: ConversationContext,
    model: str,
    tool_tasks: asyncio.TaskGroup,
) -> None:
    pending_tools: set[asyncio.Task[None]] = set()
    # `session.receive()` is a per-turn iterator (it breaks after each
    # `turn_complete`), so wrap it in a loop to keep the conversation
    # alive across turns. An empty receive() means the connection closed.
    text = ""
    usage = Usage()
    user_speech = _InputTranscription.for_model(model)
    while True:
        had_message = False
        async for message in session.receive():
            had_message = True

            if message.server_content is not None:
                await user_speech.receive(message.server_content, context)
            emitted = await _handle_server_content(message.server_content, context)
            text += emitted

            # Usage arrives on its own message field (not server_content), often
            # only once per turn; keep the latest seen value for the rollup.
            if message.usage_metadata is not None:
                usage = normalize_realtime_usage(message.usage_metadata)

            if message.tool_call is not None:
                for fc in message.tool_call.function_calls or ():
                    if fc.name and fc.id:
                        call = ToolCallEvent(id=fc.id, name=fc.name, arguments=_encode_args(fc.args))
                        # Stream subscribers await the tool inline. Dispatch
                        # each call separately to keep the reader responsive.
                        task = tool_tasks.create_task(context.send(call))
                        pending_tools.add(task)
                        task.add_done_callback(pending_tools.discard)

            if message.server_content is not None and message.server_content.turn_complete:
                if usage:
                    await context.send(
                        UsageEvent(usage, kind="model_call", model=model, provider="gemini"),
                    )
                await context.send(
                    ModelResponse(
                        message=ModelMessage(text) if text else None,
                        usage=usage,
                        model=model,
                        provider="gemini",
                    ),
                )
                text = ""
                usage = Usage()

        if not had_message:
            # On clean EOF the task group would otherwise wait for tools
            # whose results can no longer be sent to the server.
            for task in pending_tools:
                task.cancel()
            return


async def _handle_server_content(
    content: gtypes.LiveServerContent | None,
    context: ConversationContext,
) -> str:
    if content is None:
        return ""

    emitted_text = ""
    if content.output_transcription is not None and content.output_transcription.text:
        chunk = content.output_transcription.text
        emitted_text += chunk
        await context.send(ModelMessageChunk(chunk))

    if content.model_turn is not None:
        for part in content.model_turn.parts or ():
            if part.inline_data is not None and part.inline_data.data:
                await context.send(SynthesizedAudioEvent(part.inline_data.data))
            elif part.thought and part.text:
                # Thought summaries are reasoning, not reply text.
                await context.send(ModelReasoning(part.text))
            elif part.text:
                # Non-native-audio models stream text directly here rather
                # than via output_audio_transcription.
                emitted_text += part.text
                await context.send(ModelMessageChunk(part.text))

    if content.interrupted:
        # Something the client sent, usually the user's speech, cut the reply
        # off. The server has stopped the reply, but audio it already sent may
        # still be queued in the player. Sent last, so that it also drops any
        # audio that came with this message.
        await context.send(AudioInterruptedEvent())

    return emitted_text


@dataclass(slots=True)
class _InputTranscription:
    """The user's speech in the current utterance, sent as chunks and then as one completed transcript.

    The Live API does not guarantee the order of input transcriptions relative
    to other server messages. A fragment arriving after a turn boundary can
    therefore join the next utterance.
    https://ai.google.dev/api/live#BidiGenerateContentServerContent

    Live Translate processes speech continuously without waiting for turns.
    https://ai.google.dev/gemini-api/docs/live-api/live-translate#live-agent-vs-live-translation

    In live API tests, both 3.5 and 4 Live Translate sent empty input
    transcriptions during pauses. We use the first one after speech as a
    heuristic, not a documented end-of-utterance signal.
    """

    mode: Literal["utterance", "fragments", "translate"]
    heard: str = ""

    @classmethod
    def for_model(cls, model: str) -> "_InputTranscription":
        # This split is based on live API tests, not a model naming guarantee.
        # Gemini 2.5 and Live Translate sent fragments. Conversational Gemini 3.x,
        # Gemini 4 Live and Gemini Live 1 sent whole utterances without `finished`.
        name = model.rsplit("/", 1)[-1]
        if not name.startswith("gemini-") or "-live" not in name:
            return cls("fragments")
        if "-live-translate" in name:
            return cls("translate")
        if name.startswith(("gemini-2.", "gemini-live-2.5-")):
            return cls("fragments")
        return cls("utterance")

    async def receive(self, content: gtypes.LiveServerContent, context: ConversationContext) -> None:
        transcription = content.input_transcription
        if transcription is not None and transcription.text:
            await context.send(TranscriptionChunkEvent(transcription.text))
            self.heard += transcription.text

        if (
            self.mode == "utterance"
            or (transcription is not None and transcription.finished)
            or (self.mode == "translate" and transcription is not None and not transcription.text)
            or content.interrupted
            or content.generation_complete
            or content.turn_complete
        ):
            await self.complete(context)

    async def complete(self, context: ConversationContext) -> None:
        heard, self.heard = self.heard.strip(), ""
        if heard:
            await context.send(TranscriptionCompletedEvent(heard))


def _encode_args(args: dict[str, Any] | None) -> str:
    if not args:
        return "{}"
    return json.dumps(args)
