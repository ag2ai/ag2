# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for Converse usage normalization.

``prompt_tokens`` is the whole input: ``inputTokens`` plus both cache counts (ADR 0036).
"""

import pytest

from ag2.events import Usage
from test.config.bedrock._helpers import FakeBedrock, ask


@pytest.mark.asyncio
async def test_a_total_that_leaves_out_the_cache_is_recomputed(bedrock: FakeBedrock) -> None:
    """The cache counts join the input, so a reported total below input plus output is not believed."""
    bedrock.response["usage"] = {
        "inputTokens": 100,
        "outputTokens": 25,
        "totalTokens": 125,
        "cacheReadInputTokens": 40,
        "cacheWriteInputTokens": 10,
    }
    response, _ = await ask(bedrock.config())

    assert response.usage == Usage(
        prompt_tokens=150,
        completion_tokens=25,
        total_tokens=175,
        cache_read_input_tokens=40,
        cache_creation_input_tokens=10,
    )


@pytest.mark.asyncio
async def test_a_total_that_already_counts_the_cache_is_kept(bedrock: FakeBedrock) -> None:
    bedrock.response["usage"] = {
        "inputTokens": 4,
        "outputTokens": 236,
        "totalTokens": 1468,
        "cacheWriteInputTokens": 1228,
    }
    response, _ = await ask(bedrock.config())

    assert response.usage == Usage(
        prompt_tokens=1232,
        completion_tokens=236,
        total_tokens=1468,
        cache_creation_input_tokens=1228,
    )


@pytest.mark.asyncio
async def test_total_computed_when_missing(bedrock: FakeBedrock) -> None:
    bedrock.response["usage"] = {"inputTokens": 3, "outputTokens": 7}
    response, _ = await ask(bedrock.config())

    assert response.usage == Usage(prompt_tokens=3, completion_tokens=7, total_tokens=10)
    assert response.usage.cache_read_input_tokens is None
    assert response.usage.cache_creation_input_tokens is None


@pytest.mark.asyncio
async def test_a_reported_zero_cache_count_is_kept_apart_from_an_absent_one(bedrock: FakeBedrock) -> None:
    """``0`` is a measured cache miss; only a missing key means the cache was not measured."""
    bedrock.response["usage"] = {
        "inputTokens": 3,
        "outputTokens": 7,
        "totalTokens": 10,
        "cacheReadInputTokens": 0,
        "cacheWriteInputTokens": 0,
    }
    response, _ = await ask(bedrock.config())

    assert response.usage == Usage(
        prompt_tokens=3,
        completion_tokens=7,
        total_tokens=10,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
    )


@pytest.mark.asyncio
async def test_absent_usage_is_falsy(bedrock: FakeBedrock) -> None:
    del bedrock.response["usage"]
    response, _ = await ask(bedrock.config())

    assert response.usage == Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    assert not response.usage
