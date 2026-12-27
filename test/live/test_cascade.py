# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import math
import struct
from collections.abc import AsyncIterator, Sequence
from typing import Any, Self

import pytest

from ag2 import Agent
from ag2.annotations import Context
from ag2.config import LLMClient, ModelConfig, ModelProvider
from ag2.context import ConversationContext
from ag2.events import (
    AudioInterruptedEvent,
    AudioPlaybackCompletedEvent,
    AudioPlaybackStartedEvent,
    BaseEvent,
    ClientToolHandoff,
    ModelMessage,
    ModelMessageChunk,
    ModelRequest,
    ModelResponse,
    RecordedAudioEvent,
    StatusObservation,
    SynthesizedAudioEvent,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolResultEvent,
    ToolResultsEvent,
    TranscriptionCompletedEvent,
    Usage,
)
from ag2.live import CascadeConfig, LiveAgent, SilenceTurnDetector
from ag2.live.stt import STTConfig, VoiceInput
from ag2.stream import MemoryStream
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import tool
from ag2.tools.executor import nested_dispatch
from ag2.tools.types import ClientTool

SAMPLE_RATE = 24000


def pcm(seconds: float, amplitude: int) -> bytes:
    n = int(SAMPLE_RATE * seconds)
    return struct.pack(f"<{n}h", *[int(amplitude * math.sin(i * 0.1)) for i in range(n)])


def detector() -> SilenceTurnDetector:
    """Same policy as the default, scaled down so tests need less audio."""
    return SilenceTurnDetector(
        sample_rate=SAMPLE_RATE,
        silence=0.3,
        min_speech=0.1,
        prefix_padding=0.1,
    )


async def speak_one_turn(context: ConversationContext) -> None:
    """Push a full utterance — silence, speech, then the closing silence."""
    for _ in range(2):
        await context.send(RecordedAudioEvent(pcm(0.1, 0)))
    for _ in range(6):
        await context.send(RecordedAudioEvent(pcm(0.1, 6000)))
    for _ in range(4):
        await context.send(RecordedAudioEvent(pcm(0.1, 0)))


class FakeSTT(STTConfig):
    def __init__(self, text: str = "what is the weather") -> None:
        self.text = text
        self.calls: list[VoiceInput] = []

    async def transcribe(self, voice: VoiceInput, context: Context) -> str:
        self.calls.append(voice)
        await context.send(TranscriptionCompletedEvent(self.text))
        return self.text


class FakeTTS:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    async def synthesize(self, text: str) -> bytes:
        self.spoken.append(text)
        return f"audio:{text}".encode()


class FakeStreamingTTS(FakeTTS):
    async def stream(self, text: str) -> AsyncIterator[bytes]:
        self.spoken.append(text)
        for word in text.split():
            yield f"audio:{word}".encode()


class FakeTextStreamingTTS(FakeTTS):
    """Records each reply's text pieces, one list per `stream_text` call."""

    def __init__(self) -> None:
        super().__init__()
        self.replies: list[list[str]] = []
        self.closed = 0

    async def stream_text(self, text: AsyncIterator[str]) -> AsyncIterator[bytes]:
        pieces: list[str] = []
        self.replies.append(pieces)
        try:
            async for piece in text:
                pieces.append(piece)
                yield f"audio:{piece}".encode()
        finally:
            self.closed += 1


class RecordingConfig(ModelConfig):
    """`TrackingConfig`, but keeping every message list rather than the last
    message — these tests assert on what the whole history looked like."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.seen: list[Sequence[BaseEvent]] = []

    @property
    def provider(self) -> ModelProvider:
        return ModelProvider.OPENAI

    @property
    def model(self) -> str:
        return "test-model"

    def copy(self) -> Self:
        return self

    def create(self) -> LLMClient:
        inner = self.config.create()

        async def client(messages: Sequence[BaseEvent], context: Context, **kwargs: Any) -> ModelResponse:
            self.seen.append(list(messages))
            return await inner(messages, context=context, **kwargs)

        return client  # type: ignore[return-value]


class ChunkingConfig(ModelConfig):
    """Emits `ModelMessageChunk` the way a streaming provider config does,
    which `TestConfig` (whole-message only) cannot express."""

    def __init__(self, *chunks: str) -> None:
        self.chunks = chunks

    @property
    def provider(self) -> ModelProvider:
        return ModelProvider.OPENAI

    @property
    def model(self) -> str:
        return "test-model"

    def copy(self) -> Self:
        return self

    def create(self) -> LLMClient:
        async def client(messages: Sequence[BaseEvent], context: Context, **kwargs: Any) -> ModelResponse:
            for chunk in self.chunks:
                await context.send(ModelMessageChunk(chunk))
            return ModelResponse(ModelMessage("".join(self.chunks)))

        return client  # type: ignore[return-value]


def cascade(model: ModelConfig, stt: FakeSTT, tts: FakeTTS, **kwargs: Any) -> CascadeConfig:
    return CascadeConfig(
        stt=stt,
        model=model,
        tts=tts,  # type: ignore[arg-type]
        turn_detector=detector,
        **kwargs,
    )


@pytest.mark.asyncio
class TestCascadeSession:
    async def test_speaks_a_full_turn(self) -> None:
        """One utterance in, one spoken reply out — over the same events a
        native s2s session uses."""
        stt, tts = FakeSTT(), FakeTTS()
        context = ConversationContext(stream=MemoryStream())

        heard: list[bytes] = []
        context.stream.where(SynthesizedAudioEvent).subscribe(
            lambda e: heard.append(e.content),  # type: ignore[arg-type,return-value]
        )

        config = cascade(TestConfig("It is sunny."), stt, tts)
        async with config.session(context, serializer=None):  # type: ignore[arg-type]
            await speak_one_turn(context)
            await asyncio.sleep(0.05)

        assert len(stt.calls) == 1
        assert tts.spoken == ["It is sunny."]
        assert heard == [b"audio:It is sunny."]

    async def test_history_carries_the_conversation(self) -> None:
        """State lives in the stream's history, so a later turn's model call
        sees the earlier exchange without the session tracking it separately."""
        stt, tts = FakeSTT(), FakeTTS()
        model = RecordingConfig(TestConfig("First.", "Second."))
        context = ConversationContext(stream=MemoryStream())

        async with cascade(model, stt, tts).session(context, serializer=None):  # type: ignore[arg-type]
            await speak_one_turn(context)
            await asyncio.sleep(0.05)
            await speak_one_turn(context)
            await asyncio.sleep(0.05)

        requests = [e for e in model.seen[-1] if isinstance(e, ModelRequest)]
        responses = [e for e in model.seen[-1] if isinstance(e, ModelResponse)]
        assert [r.parts[0].content for r in requests] == ["what is the weather"] * 2  # type: ignore[union-attr]
        assert [r.content for r in responses] == ["First."]

    async def test_raw_audio_never_reaches_the_model(self) -> None:
        """A session logs ten-plus audio events per second; re-sending the
        recording on every turn would dwarf the transcript it accompanies."""
        stt, tts = FakeSTT(), FakeTTS()
        model = RecordingConfig(TestConfig("Understood."))
        context = ConversationContext(stream=MemoryStream())

        async with cascade(model, stt, tts).session(context, serializer=None):  # type: ignore[arg-type]
            await speak_one_turn(context)
            await asyncio.sleep(0.05)

        assert model.seen
        for messages in model.seen:
            assert not any(isinstance(e, (RecordedAudioEvent, SynthesizedAudioEvent)) for e in messages)

    async def test_retained_status_on_a_shared_stream_reaches_the_model(self) -> None:
        """A status observation saved by an agent on the same stream is projected
        to a request view, as the agent loop does, rather than passed raw."""
        stt, tts = FakeSTT(), FakeTTS()
        model = RecordingConfig(TestConfig("Understood."))
        stream = MemoryStream()
        await stream.history.replace([StatusObservation([TextInput("progress:1")], source="fixture")])
        context = ConversationContext(stream=stream)

        async with cascade(model, stt, tts).session(context, serializer=None):  # type: ignore[arg-type]
            await speak_one_turn(context)
            await asyncio.sleep(0.05)

        [status, *_] = model.seen[0]
        assert not isinstance(status, StatusObservation)
        assert isinstance(status, ModelRequest)
        assert status.parts == [TextInput("progress:1")]

    async def test_instructions_reach_the_prompt(self) -> None:
        """`LiveAgent` hands the agent prompt to the session rather than the
        context, so the session installs it — and removes it again on exit."""
        stt, tts = FakeSTT(), FakeTTS()
        context = ConversationContext(stream=MemoryStream())

        config = cascade(TestConfig("Hi."), stt, tts)
        async with config.session(context, instructions=["Be brief."], serializer=None):  # type: ignore[arg-type]
            assert context.prompt == ["Be brief."]

        assert context.prompt == []

    async def test_emits_usage(self) -> None:
        stt, tts = FakeSTT(), FakeTTS()
        context = ConversationContext(stream=MemoryStream())

        response = ModelResponse(
            message=ModelMessage("Sure."),
            usage=Usage(prompt_tokens=10, completion_tokens=5),
            model="test-model",
            provider="openai",
        )
        config = cascade(TestConfig(response), stt, tts)
        async with config.session(context, serializer=None):  # type: ignore[arg-type]
            await speak_one_turn(context)
            await asyncio.sleep(0.05)

        report = await LiveAgent.usage_report(context)
        assert report.total == Usage(prompt_tokens=10, completion_tokens=5)

    async def test_streaming_tts_speaks_per_sentence(self) -> None:
        """With a streaming TTS config, synthesis happens at sentence
        boundaries as the model produces text, not after the whole reply."""
        stt, tts = FakeSTT(), FakeStreamingTTS()
        model = ChunkingConfig(
            "The weather today is sunny and warm. ",
            "You will not need a coat.",
        )
        context = ConversationContext(stream=MemoryStream())

        # min_chars below either sentence's length, so each is sent on its own;
        # at the default of 60 the buffer batches both into one request, which
        # is what the threshold is for.
        config = cascade(model, stt, tts, min_chars=20)
        async with config.session(context, serializer=None):  # type: ignore[arg-type]
            await speak_one_turn(context)
            await asyncio.sleep(0.05)

        assert tts.spoken == [
            "The weather today is sunny and warm.",
            "You will not need a coat.",
        ]

    async def test_text_streaming_tts_takes_the_reply_as_it_streams(self) -> None:
        """A text-streaming config gets one call per reply, fed every chunk —
        no sentence buffering, so `min_chars` does not hold any text back."""
        stt, tts = FakeSTT(), FakeTextStreamingTTS()
        context = ConversationContext(stream=MemoryStream())

        heard: list[bytes] = []
        context.stream.where(SynthesizedAudioEvent).subscribe(
            lambda e: heard.append(e.content),  # type: ignore[arg-type,return-value]
        )

        config = cascade(ChunkingConfig("It is ", "sunny."), stt, tts)
        async with config.session(context, serializer=None):  # type: ignore[arg-type]
            await speak_one_turn(context)
            await asyncio.sleep(0.05)

        assert tts.replies == [["It is ", "sunny."]]
        assert heard == [b"audio:It is ", b"audio:sunny."]
        assert tts.spoken == []
        assert tts.closed == 1

    async def test_text_streaming_tts_speaks_a_non_streaming_reply(self) -> None:
        stt, tts = FakeSTT(), FakeTextStreamingTTS()
        context = ConversationContext(stream=MemoryStream())

        config = cascade(TestConfig("It is sunny."), stt, tts)
        async with config.session(context, serializer=None):  # type: ignore[arg-type]
            await speak_one_turn(context)
            await asyncio.sleep(0.05)

        assert tts.replies == [["It is sunny."]]

    async def test_barge_in_closes_the_reply_being_streamed(self) -> None:
        stt, tts = FakeSTT(), FakeTextStreamingTTS()
        started = asyncio.Event()

        class StallingConfig(ChunkingConfig):
            def create(self) -> LLMClient:
                async def client(messages: Sequence[BaseEvent], context: Context, **kwargs: Any) -> ModelResponse:
                    await context.send(ModelMessageChunk("Let me "))
                    started.set()
                    await asyncio.sleep(10)  # outlives the barge-in
                    raise AssertionError("an interrupted turn must not finish")

                return client  # type: ignore[return-value]

        context = ConversationContext(stream=MemoryStream())

        config = cascade(StallingConfig(), stt, tts, barge_in=True)
        async with config.session(context, serializer=None):  # type: ignore[arg-type]
            await speak_one_turn(context)
            await asyncio.wait_for(started.wait(), timeout=1)
            await asyncio.sleep(0.01)

            await context.send(RecordedAudioEvent(pcm(0.1, 6000)))
            await asyncio.sleep(0.05)

        assert tts.replies == [["Let me "]]
        assert tts.closed == 1

    async def test_slow_close_after_barge_in_does_not_hold_up_the_next_turn(self) -> None:
        """A realtime connection can take seconds to close: the user's next
        utterance must still be heard, and the abandoned reply's cancellation
        must not reach whoever is sending the microphone audio."""
        stt = FakeSTT()
        started = asyncio.Event()

        class SlowClosingTTS(FakeTextStreamingTTS):
            async def stream_text(self, text: AsyncIterator[str]) -> AsyncIterator[bytes]:
                try:
                    async for chunk in super().stream_text(text):
                        yield chunk
                finally:
                    await asyncio.sleep(10)  # the server is slow to finish the closing handshake

        class StallingConfig(ChunkingConfig):
            def create(self) -> LLMClient:
                async def client(messages: Sequence[BaseEvent], context: Context, **kwargs: Any) -> ModelResponse:
                    await context.send(ModelMessageChunk("Let me "))
                    started.set()
                    await asyncio.sleep(10)  # outlives the barge-in
                    raise AssertionError("an interrupted turn must not finish")

                return client  # type: ignore[return-value]

        context = ConversationContext(stream=MemoryStream())

        config = cascade(StallingConfig(), stt, SlowClosingTTS(), barge_in=True)
        async with config.session(context, serializer=None):  # type: ignore[arg-type]
            await speak_one_turn(context)
            await asyncio.wait_for(started.wait(), timeout=1)
            await asyncio.sleep(0.01)

            await asyncio.wait_for(speak_one_turn(context), timeout=1)
            await asyncio.sleep(0.05)

            assert len(stt.calls) == 2

    async def test_model_failure_closes_the_reply_being_streamed(self) -> None:
        stt, tts = FakeSTT(), FakeTextStreamingTTS()

        class FailingConfig(ChunkingConfig):
            def create(self) -> LLMClient:
                async def client(messages: Sequence[BaseEvent], context: Context, **kwargs: Any) -> ModelResponse:
                    await context.send(ModelMessageChunk("Let me "))
                    await asyncio.sleep(0.01)  # lets the reply's request open first
                    raise ConnectionError("model stream broke")

                return client  # type: ignore[return-value]

        context = ConversationContext(stream=MemoryStream())

        config = cascade(FailingConfig(), stt, tts)
        async with config.session(context, serializer=None):  # type: ignore[arg-type]
            await speak_one_turn(context)
            await asyncio.sleep(0.05)

        assert tts.replies == [["Let me "]]
        assert tts.closed == 1

    async def test_silence_produces_no_turn(self) -> None:
        stt, tts = FakeSTT(), FakeTTS()
        context = ConversationContext(stream=MemoryStream())

        async with cascade(TestConfig(), stt, tts).session(context, serializer=None):  # type: ignore[arg-type]
            for _ in range(10):
                await context.send(RecordedAudioEvent(pcm(0.1, 0)))
            await asyncio.sleep(0.05)

        assert stt.calls == []
        assert tts.spoken == []

    async def test_blip_below_min_speech_is_ignored(self) -> None:
        """A cough is not a turn — too short to be worth an STT round-trip."""
        stt, tts = FakeSTT(), FakeTTS()
        context = ConversationContext(stream=MemoryStream())

        async with cascade(TestConfig(), stt, tts).session(context, serializer=None):  # type: ignore[arg-type]
            await context.send(RecordedAudioEvent(pcm(0.05, 6000)))
            for _ in range(4):
                await context.send(RecordedAudioEvent(pcm(0.1, 0)))
            await asyncio.sleep(0.05)

        assert stt.calls == []


@pytest.mark.asyncio
class TestBargeIn:
    async def test_new_speech_interrupts_the_reply(self) -> None:
        """Talking over a reply cancels it and tells the player to drop audio
        it has already queued."""
        stt, tts = FakeSTT(), FakeTTS()
        started = asyncio.Event()

        class SlowConfig(ChunkingConfig):
            def create(self) -> LLMClient:
                async def client(messages: Sequence[BaseEvent], context: Context, **kwargs: Any) -> ModelResponse:
                    started.set()
                    await asyncio.sleep(10)  # outlives the barge-in
                    raise AssertionError("an interrupted turn must not finish")

                return client  # type: ignore[return-value]

        context = ConversationContext(stream=MemoryStream())
        interrupts: list[AudioInterruptedEvent] = []
        context.stream.where(AudioInterruptedEvent).subscribe(
            lambda e: interrupts.append(e),  # type: ignore[arg-type,return-value]
        )

        config = cascade(SlowConfig(), stt, tts, barge_in=True)
        async with config.session(context, serializer=None):  # type: ignore[arg-type]
            await speak_one_turn(context)
            await asyncio.wait_for(started.wait(), timeout=1)

            # A second utterance begins while the model is still thinking.
            await context.send(RecordedAudioEvent(pcm(0.1, 6000)))
            await asyncio.sleep(0.05)

        assert len(interrupts) == 1
        assert tts.spoken == []

    async def test_disabled_barge_in_lets_the_reply_finish(self) -> None:
        stt, tts = FakeSTT(), FakeTTS()
        context = ConversationContext(stream=MemoryStream())
        interrupts: list[AudioInterruptedEvent] = []
        context.stream.where(AudioInterruptedEvent).subscribe(
            lambda e: interrupts.append(e),  # type: ignore[arg-type,return-value]
        )

        config = cascade(TestConfig("Done.", "Again."), stt, tts, barge_in=False)
        async with config.session(context, serializer=None):  # type: ignore[arg-type]
            await speak_one_turn(context)
            await context.send(RecordedAudioEvent(pcm(0.1, 6000)))
            await asyncio.sleep(0.05)

        assert interrupts == []
        assert tts.spoken == ["Done."]


@pytest.mark.asyncio
class TestHalfDuplex:
    """On speakers the microphone hears the reply. A session that acts on that
    audio interrupts its own sentence and then answers its own words."""

    async def test_microphone_is_ignored_while_the_reply_plays(self) -> None:
        stt, tts = FakeSTT(), FakeTTS()
        context = ConversationContext(stream=MemoryStream())

        async with cascade(TestConfig("Done.", "Again."), stt, tts).session(context, serializer=None):  # type: ignore[arg-type]
            await context.send(AudioPlaybackStartedEvent())
            # The reply, coming back in through the mic as a full utterance.
            await speak_one_turn(context)
            await asyncio.sleep(0.05)

        assert stt.calls == []
        assert tts.spoken == []

    async def test_listens_again_once_the_speaker_falls_silent(self) -> None:
        stt, tts = FakeSTT(), FakeTTS()
        context = ConversationContext(stream=MemoryStream())

        async with cascade(TestConfig("Done.", "Again."), stt, tts).session(context, serializer=None):  # type: ignore[arg-type]
            await context.send(AudioPlaybackStartedEvent())
            await context.send(RecordedAudioEvent(pcm(0.1, 6000)))
            await context.send(AudioPlaybackCompletedEvent())

            await speak_one_turn(context)
            await asyncio.sleep(0.05)

        assert tts.spoken == ["Done."]

    async def test_barge_in_keeps_listening_through_playback(self) -> None:
        """Opting in means trusting the mic during playback — the gate is off."""
        stt, tts = FakeSTT(), FakeTTS()
        context = ConversationContext(stream=MemoryStream())

        config = cascade(TestConfig("Done.", "Again."), stt, tts, barge_in=True)
        async with config.session(context, serializer=None):  # type: ignore[arg-type]
            await context.send(AudioPlaybackStartedEvent())
            await speak_one_turn(context)
            await asyncio.sleep(0.05)

        assert stt.calls != []


@pytest.mark.asyncio
class TestLiveAgentIntegration:
    async def test_nested_calls_stay_out_of_model_inputs(self) -> None:
        @tool
        def lookup(key: str) -> str:
            return f"private {key}"

        @tool
        async def report(context: Context) -> str:
            async with nested_dispatch(context, allowed=[lookup]) as dispatch:
                row = await dispatch("lookup", {"key": "argument"})
            assert row.result.parts == [TextInput("private argument")]
            return "public"

        outer = ToolCallEvent("report")
        model = TrackingConfig(TestConfig(outer, "done"))
        agent = LiveAgent("voice", config=cascade(model, FakeSTT(), FakeTTS()), tools=[lookup, report])
        async with agent.run() as context, context.stream.get(SynthesizedAudioEvent) as spoken:
            await speak_one_turn(context)
            await asyncio.wait_for(spoken, timeout=1)

        _, second = model.calls
        assert [e for e in second.messages if isinstance(e, (ToolCallEvent, ToolResultEvent))] == [
            outer,
            ToolResultEvent.from_call(outer, "public"),
        ]

    async def test_nested_delegation_is_observed_but_not_replayed_to_the_cascade(self) -> None:
        delegate = Agent("research", config=TestConfig("private-result")).as_tool(description="Research")

        @tool
        async def report(context: Context) -> str:
            async with nested_dispatch(context, allowed=[delegate]) as dispatch:
                await dispatch(delegate.name, {"objective": "private-objective"})
            return "public"

        model = TrackingConfig(TestConfig(ToolCallEvent("report"), "done"))
        agent = LiveAgent("voice", config=cascade(model, FakeSTT(), FakeTTS()), tools=[delegate, report])
        async with agent.run() as context, context.stream.get(SynthesizedAudioEvent) as spoken:
            await speak_one_turn(context)
            await asyncio.wait_for(spoken, timeout=2)
        _, second = model.calls
        history = str([event.to_dict() for event in await context.stream.history.get_events()])
        assert "private-result" in history and "private-objective" in history
        sent = str([event.to_dict() for event in second.messages])
        assert "public" in sent and "private-" not in sent

    async def test_next_utterance_replays_mixed_tool_batch_without_handoff(self) -> None:
        @tool(name="local")
        def local_tool() -> str:
            return "amber"

        local = ToolCallEvent(name="local")
        remote = ToolCallEvent(name="remote")
        response = ModelResponse(tool_calls=ToolCallsEvent([local, remote]))
        local_result = ToolResultsEvent([ToolResultEvent.from_call(local, "amber")])
        remote_result = ToolResultsEvent([ToolResultEvent.from_call(remote, "indigo")])
        client_tool = ClientTool({"function": {"name": "remote", "description": "Remote tool", "parameters": {}}})
        model = TrackingConfig(TestConfig(response, "Done."))
        stream = MemoryStream(persist_all=True)
        agent = LiveAgent(
            "voice",
            config=cascade(model, FakeSTT(), FakeTTS()),
            tools=[local_tool, client_tool],
            stream=stream,
        )

        async with agent.run() as context:
            async with stream.get(ClientToolHandoff) as handoff:
                await speak_one_turn(context)
                await asyncio.wait_for(handoff, timeout=1)

            assert len(model.calls) == 1
            await context.send(remote_result)
            async with stream.get(ModelResponse) as next_response:
                await speak_one_turn(context)
                await asyncio.wait_for(next_response, timeout=1)

        _, second_call = model.calls
        assert [event for event in second_call.messages if isinstance(event, (ModelResponse, ToolResultsEvent))] == [
            response,
            local_result,
            remote_result,
        ]

    async def test_tool_call_round_trip(self) -> None:
        """Tool calls run through the executor `LiveAgent` registered, and the
        result feeds a second model call whose answer is spoken."""
        stt, tts = FakeSTT(), FakeTTS()
        called: list[str] = []

        def get_weather(city: str) -> str:
            called.append(city)
            return "sunny"

        model = TestConfig(
            ToolCallEvent(name="get_weather", arguments='{"city": "Berlin"}'),
            "It is sunny in Berlin.",
        )

        agent = LiveAgent(
            "assistant",
            config=cascade(model, stt, tts),
            tools=[get_weather],
        )

        async with agent.run() as context:
            await speak_one_turn(context)
            await asyncio.sleep(0.1)

        assert called == ["Berlin"]
        assert tts.spoken == ["It is sunny in Berlin."]

    @pytest.mark.parametrize("tts_cls", [FakeTTS, FakeTextStreamingTTS])
    async def test_words_before_a_tool_call_are_spoken_before_it_runs(self, tts_cls: type[FakeTTS]) -> None:
        """Each model response is its own reply: what the model says before a
        tool call is not held back until the tool has answered."""
        stt, tts = FakeSTT(), tts_cls()
        heard_at_call: list[int] = []
        heard: list[bytes] = []

        def get_weather(city: str) -> str:
            heard_at_call.append(len(heard))
            return "sunny"

        model = TestConfig(
            ModelMessageChunk("Let me check."),
            ModelResponse(
                ModelMessage("Let me check."),
                tool_calls=ToolCallsEvent([ToolCallEvent(name="get_weather", arguments='{"city": "Berlin"}')]),
            ),
            "It is sunny in Berlin.",
        )

        agent = LiveAgent("assistant", config=cascade(model, stt, tts, min_chars=1), tools=[get_weather])

        async with agent.run() as context:
            context.stream.where(SynthesizedAudioEvent).subscribe(
                lambda e: heard.append(e.content),  # type: ignore[arg-type,return-value]
            )
            await speak_one_turn(context)
            await asyncio.sleep(0.1)

        assert heard_at_call == [1]
        assert heard == [b"audio:Let me check.", b"audio:It is sunny in Berlin."]

    async def test_run_tool_overrides_an_agent_tool_of_the_same_name(self) -> None:
        stt, tts = FakeSTT(), FakeTTS()
        runs: list[str] = []

        @tool(name="deploy")
        def agent_deploy() -> str:
            runs.append("agent")
            return "deployed"

        @tool(name="deploy")
        def run_deploy() -> str:
            runs.append("run")
            return "deployed"

        model = TestConfig(ToolCallEvent(name="deploy", arguments="{}"), "Deployed.")
        agent = LiveAgent("assistant", config=cascade(model, stt, tts), tools=[agent_deploy])

        async with agent.run(tools=[run_deploy]) as context:
            await speak_one_turn(context)
            await asyncio.sleep(0.1)

        assert runs == ["run"]
        assert tts.spoken == ["Deployed."]

    async def test_drives_a_live_agent_like_any_realtime_config(self) -> None:
        """The whole point: `LiveAgent` needs no knowledge that this config is
        a cascade rather than a native speech-to-speech session."""
        stt, tts = FakeSTT(), FakeTTS()

        agent = LiveAgent(
            "assistant",
            prompt="You are terse.",
            config=cascade(TestConfig("Understood."), stt, tts),
        )

        async with agent.run() as context:
            await speak_one_turn(context)
            await asyncio.sleep(0.05)

        assert tts.spoken == ["Understood."]
