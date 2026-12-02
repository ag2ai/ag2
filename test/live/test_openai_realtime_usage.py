# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

pytest.importorskip("openai")

from collections.abc import AsyncIterator, Iterable
from types import SimpleNamespace
from typing import cast

from openai.resources.realtime.realtime import AsyncRealtimeConnection
from openai.types.realtime.conversation_item_input_audio_transcription_completed_event import (
    ConversationItemInputAudioTranscriptionCompletedEvent,
    UsageTranscriptTextUsageDuration,
    UsageTranscriptTextUsageTokens,
)
from openai.types.realtime.realtime_response_usage import RealtimeResponseUsage
from openai.types.realtime.realtime_response_usage_input_token_details import (
    RealtimeResponseUsageInputTokenDetails,
)

from ag2.context import ConversationContext
from ag2.events import ModelResponse, TranscriptionCompletedEvent, Usage, UsageEvent
from ag2.live import LiveAgent
from ag2.live.openai import _pump_events, normalize_realtime_usage, normalize_transcription_usage
from ag2.stream import MemoryStream


def test_maps_standard_fields() -> None:
    usage = RealtimeResponseUsage(
        input_tokens=100,
        output_tokens=40,
        total_tokens=140,
        input_token_details=RealtimeResponseUsageInputTokenDetails(cached_tokens=30),
    )

    assert normalize_realtime_usage(usage) == Usage(
        prompt_tokens=100,
        completion_tokens=40,
        total_tokens=140,
        cache_read_input_tokens=30,
    )


def test_without_input_details() -> None:
    usage = RealtimeResponseUsage(
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        input_token_details=None,
    )

    assert normalize_realtime_usage(usage) == Usage(
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
    )


def test_none_usage_is_empty() -> None:
    assert normalize_realtime_usage(None) == Usage()


def test_maps_transcription_token_usage() -> None:
    usage = UsageTranscriptTextUsageTokens(input_tokens=30, output_tokens=10, total_tokens=40, type="tokens")

    assert normalize_transcription_usage(usage) == Usage(
        prompt_tokens=30,
        completion_tokens=10,
        total_tokens=40,
    )


def test_transcription_duration_usage_reports_nothing() -> None:
    """Duration billing has no field on ``Usage``, so there is nothing to count."""
    usage = UsageTranscriptTextUsageDuration(seconds=12.5, type="duration")

    assert normalize_transcription_usage(usage) == Usage()


def test_transcription_none_usage_is_empty() -> None:
    assert normalize_transcription_usage(None) == Usage()


class _FakeConnection:
    """Stands in for the realtime connection so events never touch the network."""

    def __init__(self, events: Iterable[object]) -> None:
        self._events = list(events)

    def __aiter__(self) -> AsyncIterator[object]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[object]:
        for event in self._events:
            yield event


def _connection(events: Iterable[object]) -> AsyncRealtimeConnection:
    return cast("AsyncRealtimeConnection", _FakeConnection(events))


@pytest.mark.asyncio
class TestTranscriptionUsagePump:
    async def test_completed_event_emits_transcription_usage(self) -> None:
        completed = ConversationItemInputAudioTranscriptionCompletedEvent(
            content_index=0,
            event_id="evt_1",
            item_id="item_1",
            transcript="hello",
            type="conversation.item.input_audio_transcription.completed",
            usage=UsageTranscriptTextUsageTokens(input_tokens=30, output_tokens=10, total_tokens=40, type="tokens"),
        )
        done = SimpleNamespace(
            type="response.done",
            response=SimpleNamespace(
                usage=RealtimeResponseUsage(
                    input_tokens=100,
                    output_tokens=40,
                    total_tokens=140,
                    input_token_details=None,
                )
            ),
        )
        context = ConversationContext(stream=MemoryStream())

        await _pump_events(_connection([completed, done]), context, "gpt-realtime")

        events = list(await context.stream.history.get_events())
        assert TranscriptionCompletedEvent("hello") in events
        assert UsageEvent(Usage(30, 10, 40), kind="transcription") in events
        assert UsageEvent(Usage(100, 40, 140), kind="model_call") in events

    async def test_transcription_usage_is_not_double_counted(self) -> None:
        """Transcription is billed at the ASR rate, separately from the
        response usage — the report sums both, the response carries only its own."""
        completed = ConversationItemInputAudioTranscriptionCompletedEvent(
            content_index=0,
            event_id="evt_1",
            item_id="item_1",
            transcript="hello",
            type="conversation.item.input_audio_transcription.completed",
            usage=UsageTranscriptTextUsageTokens(input_tokens=30, output_tokens=10, total_tokens=40, type="tokens"),
        )
        done = SimpleNamespace(
            type="response.done",
            response=SimpleNamespace(
                usage=RealtimeResponseUsage(
                    input_tokens=100,
                    output_tokens=40,
                    total_tokens=140,
                    input_token_details=None,
                )
            ),
        )
        context = ConversationContext(stream=MemoryStream())

        await _pump_events(_connection([completed, done]), context, "gpt-realtime")

        events = list(await context.stream.history.get_events())
        [response] = [e for e in events if isinstance(e, ModelResponse)]
        assert response.usage == Usage(100, 40, 140)

        report = await LiveAgent.usage_report(context)
        assert report.total == Usage(130, 50, 180)
        assert report.by_kind == {
            "transcription": Usage(30, 10, 40),
            "model_call": Usage(100, 40, 140),
        }

    async def test_duration_transcription_emits_no_usage_event(self) -> None:
        completed = ConversationItemInputAudioTranscriptionCompletedEvent(
            content_index=0,
            event_id="evt_1",
            item_id="item_1",
            transcript="hello",
            type="conversation.item.input_audio_transcription.completed",
            usage=UsageTranscriptTextUsageDuration(seconds=12.5, type="duration"),
        )
        context = ConversationContext(stream=MemoryStream())

        await _pump_events(_connection([completed]), context, "gpt-realtime")

        events = list(await context.stream.history.get_events())
        assert TranscriptionCompletedEvent("hello") in events
        assert not [e for e in events if isinstance(e, UsageEvent)]
