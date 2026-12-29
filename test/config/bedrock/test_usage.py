# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Converse input includes uncached tokens plus both cache counts (ADR 0036)."""

import pytest

from ag2 import Context
from ag2.events import Usage
from test.config.bedrock._helpers import FakeBedrock, ask


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        pytest.param(
            {
                "inputTokens": 100,
                "outputTokens": 25,
                "totalTokens": 125,
                "cacheReadInputTokens": 40,
                "cacheWriteInputTokens": 10,
            },
            Usage(
                prompt_tokens=150,
                completion_tokens=25,
                total_tokens=175,
                cache_read_input_tokens=40,
                cache_creation_input_tokens=10,
            ),
            id="total-excludes-cache",
        ),
        pytest.param(
            {"inputTokens": 4, "outputTokens": 236, "totalTokens": 1468, "cacheWriteInputTokens": 1228},
            Usage(prompt_tokens=1232, completion_tokens=236, total_tokens=1468, cache_creation_input_tokens=1228),
            id="total-includes-cache",
        ),
        pytest.param(
            {"inputTokens": 3, "outputTokens": 7, "totalTokens": 12},
            Usage(prompt_tokens=3, completion_tokens=7, total_tokens=12),
            id="larger-provider-total",
        ),
        pytest.param(
            {"inputTokens": 3, "outputTokens": 7},
            Usage(prompt_tokens=3, completion_tokens=7, total_tokens=10),
            id="missing-total",
        ),
        pytest.param(
            {
                "inputTokens": 3,
                "outputTokens": 7,
                "totalTokens": 10,
                "cacheReadInputTokens": 0,
                "cacheWriteInputTokens": 0,
            },
            Usage(
                prompt_tokens=3,
                completion_tokens=7,
                total_tokens=10,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            ),
            id="measured-zero-cache-counts",
        ),
    ],
)
async def test_usage(
    bedrock: FakeBedrock, context: Context, streaming: bool, usage: dict[str, int], expected: Usage
) -> None:
    if streaming:
        bedrock.stream_events.append(("metadata", {"usage": usage, "metrics": {}}))
    else:
        bedrock.response["usage"] = usage

    response, _ = await ask(bedrock.config(streaming=streaming), context)

    assert response.usage == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_absent_usage_is_falsy(bedrock: FakeBedrock, context: Context, streaming: bool) -> None:
    del bedrock.response["usage"]
    response, _ = await ask(bedrock.config(streaming=streaming), context)

    assert response.usage == (Usage() if streaming else Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0))
    assert not response.usage
