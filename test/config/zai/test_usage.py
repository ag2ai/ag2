# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from zai.types.chat.chat_completion import CompletionTokensDetails, CompletionUsage, PromptTokensDetails
from zai.types.chat.chat_completion_chunk import CompletionUsage as ChunkUsage

from ag2.config.zai.mappers import normalize_usage
from ag2.events import Usage


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param(None, Usage(), id="absent"),
        pytest.param(
            ChunkUsage(prompt_tokens=10, completion_tokens=5, total_tokens=18),
            Usage(prompt_tokens=10, completion_tokens=5, total_tokens=18),
            id="provider-total-wins",
        ),
        pytest.param(
            CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            id="measured-zero",
        ),
    ],
)
def test_usage(raw: CompletionUsage | ChunkUsage | None, expected: Usage) -> None:
    assert normalize_usage(raw) == expected


@pytest.mark.parametrize(("cached", "reasoning"), [(3, 2), (0, 0)])
def test_cache_and_reasoning_details(cached: int, reasoning: int) -> None:
    usage = CompletionUsage(
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=cached),
        completion_tokens_details=CompletionTokensDetails(reasoning_tokens=reasoning),
    )

    assert normalize_usage(usage) == Usage(
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
        cache_read_input_tokens=cached,
        thinking_tokens=reasoning,
    )
