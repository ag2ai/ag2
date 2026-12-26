# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for Anthropic client usage normalization.

``prompt_tokens`` is the whole input: ``input_tokens`` plus both cache counts (ADR 0036).
"""

import httpx2
import pytest
from anthropic.types import Message, TextBlock
from anthropic.types import Usage as AnthropicUsage

from ag2 import Context
from ag2.config.anthropic.mappers import normalize_usage
from ag2.events import Usage
from test.config.anthropic._helpers import call_with_mocked_response, stream_response


def test_normalize_usage_none() -> None:
    assert normalize_usage(None) == Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)


@pytest.mark.asyncio()
@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        pytest.param(
            {"input_tokens": 100, "output_tokens": 25},
            Usage(prompt_tokens=100, completion_tokens=25, total_tokens=125),
            id="no-cache-counts",
        ),
        pytest.param(
            {"input_tokens": 3, "output_tokens": 10, "cache_creation_input_tokens": 5058},
            Usage(prompt_tokens=5061, completion_tokens=10, total_tokens=5071, cache_creation_input_tokens=5058),
            id="cache-creation-only",
        ),
        pytest.param(
            {"input_tokens": 3, "output_tokens": 14, "cache_read_input_tokens": 5043},
            Usage(prompt_tokens=5046, completion_tokens=14, total_tokens=5060, cache_read_input_tokens=5043),
            id="cache-read-only",
        ),
        pytest.param(None, Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0), id="no-usage"),
    ],
)
async def test_json_response_usage(context: Context, usage: dict[str, int] | None, expected: Usage) -> None:
    payload = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5",
        "content": [{"type": "text", "text": "Hello"}],
        "stop_reason": "end_turn",
        **({"usage": usage} if usage is not None else {}),
    }
    result = await call_with_mocked_response(httpx2.Response(200, json=payload), context, streaming=False)

    assert result.usage == expected


@pytest.mark.asyncio()
async def test_process_stream_normalizes_usage(context: Context) -> None:
    message = Message(
        id="msg_1",
        type="message",
        role="assistant",
        model="claude-sonnet-5",
        content=[TextBlock(type="text", text="Hi")],
        stop_reason="end_turn",
        usage=AnthropicUsage(input_tokens=50, output_tokens=12, cache_read_input_tokens=4000),
    )
    result = await call_with_mocked_response(stream_response(message), context, streaming=True)

    assert result.content == "Hi"
    assert result.usage == Usage(
        prompt_tokens=4050,
        completion_tokens=12,
        total_tokens=4062,
        cache_read_input_tokens=4000,
    )
    assert result.usage.cache_creation_input_tokens is None
