# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Preserve the distinction between absent and measured-zero usage on the wire."""

import httpx2
import pytest
from anthropic.types import Message, TextBlock
from anthropic.types import Usage as AnthropicUsage

from ag2 import Context
from ag2.events import Usage, UsageEvent
from ag2.usage import UsageReport
from test.config.anthropic._helpers import call_with_mocked_response, stream_response


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize(
    "counts,expected",
    [
        pytest.param({}, Usage(prompt_tokens=12, completion_tokens=8, total_tokens=20), id="omitted"),
        pytest.param(
            {"output_tokens_details": {"thinking_tokens": 0}},
            Usage(prompt_tokens=12, completion_tokens=8, total_tokens=20, thinking_tokens=0),
            id="zero-thinking",
        ),
        pytest.param(
            {"output_tokens": 300, "output_tokens_details": {"thinking_tokens": 214}},
            Usage(prompt_tokens=12, completion_tokens=300, total_tokens=312, thinking_tokens=214),
            id="thinking-within-output",
        ),
        pytest.param(
            {"cache_creation_input_tokens": 0},
            Usage(prompt_tokens=12, completion_tokens=8, total_tokens=20, cache_creation_input_tokens=0),
            id="zero-writes",
        ),
        pytest.param(
            {"cache_read_input_tokens": 0},
            Usage(prompt_tokens=12, completion_tokens=8, total_tokens=20, cache_read_input_tokens=0),
            id="zero-reads",
        ),
        pytest.param(
            {"cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
            Usage(
                prompt_tokens=12,
                completion_tokens=8,
                total_tokens=20,
                cache_creation_input_tokens=0,
                cache_read_input_tokens=0,
            ),
            id="both-measured-zero",
        ),
        pytest.param(
            {
                "cache_creation_input_tokens": 1000,
                "cache_creation": {"ephemeral_1h_input_tokens": 800, "ephemeral_5m_input_tokens": 200},
            },
            Usage(
                prompt_tokens=1012,
                completion_tokens=8,
                total_tokens=1020,
                cache_creation_input_tokens=1000,
                cache_creation_extended_input_tokens=800,
            ),
            id="extended-usage",
        ),
        pytest.param(
            {"cache_creation_input_tokens": 1000},
            Usage(prompt_tokens=1012, completion_tokens=8, total_tokens=1020, cache_creation_input_tokens=1000),
            id="no-retention-breakdown",
        ),
        pytest.param(
            {"cache_read_input_tokens": 4000},
            Usage(prompt_tokens=4012, completion_tokens=8, total_tokens=4020, cache_read_input_tokens=4000),
            id="read-only",
        ),
        pytest.param(
            {"cache_creation_input_tokens": 100, "cache_read_input_tokens": 50},
            Usage(
                prompt_tokens=162,
                completion_tokens=8,
                total_tokens=170,
                cache_creation_input_tokens=100,
                cache_read_input_tokens=50,
            ),
            id="reads-and-writes",
        ),
        pytest.param(
            {
                "server_tool_use": {"web_search_requests": 3, "web_fetch_requests": 1},
                "service_tier": "standard",
                "inference_geo": "us",
            },
            Usage(prompt_tokens=12, completion_tokens=8, total_tokens=20),
            id="non-token-labels",
        ),
    ],
)
async def test_usage_after_sdk_parsing(
    context: Context, streaming: bool, counts: dict[str, object], expected: Usage
) -> None:
    usage = {"input_tokens": 12, "output_tokens": 8, **counts}
    message = Message(
        id="msg_1",
        type="message",
        role="assistant",
        model="claude-haiku-4-5",
        content=[TextBlock(type="text", text="ok")],
        stop_reason="end_turn",
        usage=AnthropicUsage.model_validate(usage),
    )
    reply = (
        stream_response(message)
        if streaming
        else httpx2.Response(200, json=message.model_dump(mode="json", exclude_unset=True))
    )
    result = await call_with_mocked_response(reply, context, streaming=streaming)
    assert result.content == "ok"
    assert result.usage == expected
    report = UsageReport.from_events([UsageEvent(usage=result.usage, kind="model_call")])
    assert report.total == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("thinking,prompt,output", [(45, 36, 269), (0, 16, 4)])
async def test_provider_payload_with_measured_zero_counts(
    context: Context, thinking: int, prompt: int, output: int
) -> None:
    # The API reports zero cache counts even on calls that did not use caching.
    payload = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {
            "cache_creation": {"ephemeral_1h_input_tokens": 0, "ephemeral_5m_input_tokens": 0},
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "inference_geo": "global",
            "input_tokens": prompt,
            "output_tokens": output,
            "output_tokens_details": {"thinking_tokens": thinking},
            "server_tool_use": None,
            "service_tier": "standard",
        },
    }
    response = await call_with_mocked_response(httpx2.Response(200, json=payload), context, streaming=False)
    assert response.usage == Usage(
        prompt_tokens=prompt,
        completion_tokens=output,
        total_tokens=prompt + output,
        cache_creation_input_tokens=0,
        cache_creation_extended_input_tokens=0,
        cache_read_input_tokens=0,
        thinking_tokens=thinking,
    )


@pytest.mark.asyncio
async def test_missing_usage_defaults_to_zero_totals(context: Context) -> None:
    payload = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5",
        "content": [{"type": "text", "text": "Hello"}],
        "stop_reason": "end_turn",
    }
    result = await call_with_mocked_response(httpx2.Response(200, json=payload), context, streaming=False)
    assert result.content == "Hello"
    assert result.usage == Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
