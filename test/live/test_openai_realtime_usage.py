# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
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
from ag2.events import ModelResponse, TranscriptionCompletedEvent, Usage, UsageEvent
from ag2.live import LiveAgent, OpenAIRealTimeConfig
from ag2.live.openai import InputConfig
from ag2.usage import UsageRecord


def _transcription_completed(usage: dict[str, str | int | float] | None) -> dict[str, object]:
    completed: dict[str, object] = {
        "type": "conversation.item.input_audio_transcription.completed",
        "event_id": "evt_transcription",
        "item_id": "item_audio",
        "content_index": 0,
        "transcript": "hello",
    }
    if usage is not None:
        completed["usage"] = usage
    return completed


async def _replay_turn(
    connection: ServerConnection,
    *,
    response_usage: dict[str, object] | None,
    transcription_event: dict[str, object] | None,
) -> None:
    await connection.recv()  # session.update
    if transcription_event is not None:
        await connection.send(json.dumps(transcription_event))
    await connection.send(
        json.dumps({
            "type": "response.done",
            "event_id": "evt_response",
            "response": {
                "id": "resp_1",
                "object": "realtime.response",
                "status": "completed",
                "output": [],
                "usage": response_usage,
            },
        })
    )
    await connection.wait_closed()


async def _run_replayed_turn(
    response_usage: dict[str, object] | None,
    *,
    transcription_event: dict[str, object] | None = None,
    override: RealtimeSessionCreateRequestParam | None = None,
) -> tuple[ModelResponse, ConversationContext]:
    stream = MemoryStream()
    context = ConversationContext(stream=stream)
    handler = partial(_replay_turn, response_usage=response_usage, transcription_event=transcription_event)
    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        async with AsyncOpenAI(api_key="test-key", websocket_base_url=f"ws://127.0.0.1:{port}") as client:
            config = OpenAIRealTimeConfig(
                "gpt-realtime",
                input=InputConfig(transcription={"model": "gpt-4o-mini-transcribe"}),
                session=override,
                client=client,
            )
            async with stream.get(ModelResponse) as reply, config.session(context, serializer=PydanticSerializer()):
                response = await asyncio.wait_for(reply, timeout=5)
    return response, context


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response_usage", "expected"),
    [
        pytest.param(
            {
                "input_tokens": 100,
                "output_tokens": 40,
                "total_tokens": 140,
                "input_token_details": {"cached_tokens": 30},
            },
            Usage(100, 40, 140, cache_read_input_tokens=30),
            id="cached-input",
        ),
        pytest.param(
            {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            Usage(10, 5, 15),
            id="no-input-details",
        ),
        pytest.param(None, Usage(), id="no-response-usage"),
    ],
)
async def test_reports_realtime_response_usage(response_usage: dict[str, object] | None, expected: Usage) -> None:
    response, context = await _run_replayed_turn(response_usage)

    report = await LiveAgent.usage_report(context)
    assert response.usage == expected
    assert report.total == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transcription_usage", "override", "expected_transcription"),
    [
        pytest.param(
            {"type": "tokens", "input_tokens": 30, "output_tokens": 10, "total_tokens": 40},
            None,
            UsageRecord(Usage(30, 10, 40), "transcription", "gpt-4o-mini-transcribe", "openai"),
            id="configured-asr-model",
        ),
        pytest.param(
            {"type": "tokens", "input_tokens": 30, "output_tokens": 10, "total_tokens": 39},
            {"type": "realtime", "audio": {"input": {"transcription": {"model": "gpt-live-transcribe"}}}},
            UsageRecord(Usage(30, 10, 40), "transcription", "gpt-live-transcribe", "openai"),
            id="session-override-and-inconsistent-total",
        ),
        pytest.param(
            {"type": "tokens", "input_tokens": 30, "output_tokens": 10, "total_tokens": 40},
            {"type": "realtime", "audio": {"input": {"transcription": {"language": "en"}}}},
            UsageRecord(Usage(30, 10, 40), "transcription", None, "openai"),
            id="unknown-asr-model",
        ),
        pytest.param({"type": "duration", "seconds": 12.5}, None, None, id="duration-billing"),
        pytest.param(None, None, None, id="missing-usage"),
    ],
)
async def test_reports_realtime_transcription_usage(
    transcription_usage: dict[str, str | int | float] | None,
    override: RealtimeSessionCreateRequestParam | None,
    expected_transcription: UsageRecord | None,
) -> None:
    response, context = await _run_replayed_turn(
        {"input_tokens": 100, "output_tokens": 40, "total_tokens": 140},
        transcription_event=_transcription_completed(transcription_usage),
        override=override,
    )

    events = list(await context.stream.history.get_events())
    report = await LiveAgent.usage_report(context)
    assert TranscriptionCompletedEvent("hello") in events
    model_usage = Usage(100, 40, 140)
    assert response.usage == model_usage
    expected_records: tuple[UsageRecord, ...] = (UsageRecord(model_usage, "model_call", "gpt-realtime", "openai"),)
    expected_by_model = {"gpt-realtime": model_usage}
    expected_total = model_usage
    if expected_transcription is not None:
        expected_records = (expected_transcription, *expected_records)
        expected_total += expected_transcription.usage
        if expected_transcription.model is not None:
            expected_by_model[expected_transcription.model] = expected_transcription.usage
    assert sum(isinstance(event, UsageEvent) for event in events) == len(expected_records)
    assert report.records == expected_records
    assert report.by_model == expected_by_model
    assert report.total == expected_total
