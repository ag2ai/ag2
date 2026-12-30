# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from google.genai import types
from google.genai.types import GenerateContentResponseUsageMetadata as Metadata

from ag2 import Agent
from ag2.config.gemini.mappers import normalize_usage
from ag2.events import ModelMessage, ModelResponse, Usage

from ._helpers import GeminiAPI, candidate


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        (Metadata(), Usage()),
        (Metadata(prompt_token_count=50), Usage(prompt_tokens=50)),
        (Metadata(tool_use_prompt_token_count=40), Usage(prompt_tokens=40)),
        (
            Metadata(
                prompt_token_count=100, candidates_token_count=20, total_token_count=160, tool_use_prompt_token_count=40
            ),
            Usage(prompt_tokens=140, completion_tokens=20, total_tokens=160),
        ),
        (
            Metadata(
                prompt_token_count=10,
                candidates_token_count=5,
                thoughts_token_count=40,
                total_token_count=62,
                tool_use_prompt_token_count=7,
                cached_content_token_count=8,
            ),
            Usage(
                prompt_tokens=17, completion_tokens=45, total_tokens=62, thinking_tokens=40, cache_read_input_tokens=8
            ),
        ),
    ],
    ids=["empty", "partial", "tool-only", "tool-and-prompt", "cache-tools-and-thinking"],
)
def test_normalize_usage(metadata: Metadata, expected: Usage) -> None:
    assert normalize_usage(metadata) == expected


@pytest.mark.parametrize(("cached", "expected"), [(None, None), (0, None), (50, 50)])
def test_cache_is_a_breakdown_of_prompt_tokens(cached: int | None, expected: int | None) -> None:
    metadata = Metadata(
        prompt_token_count=100, candidates_token_count=20, total_token_count=120, cached_content_token_count=cached
    )
    assert normalize_usage(metadata) == Usage(
        prompt_tokens=100, completion_tokens=20, total_tokens=120, cache_read_input_tokens=expected
    )


@pytest.mark.parametrize(
    ("candidates", "thoughts", "completion"),
    [
        (5, 40, 45),
        (None, 40, 40),
        (0, 40, 40),
        (5, None, 5),
        (5, 0, 5),
        (0, 0, 0),
        (None, 0, None),
        (None, None, None),
    ],
)
def test_completion_includes_thinking(candidates: int | None, thoughts: int | None, completion: int | None) -> None:
    metadata = Metadata(
        prompt_token_count=10, candidates_token_count=candidates, thoughts_token_count=thoughts, total_token_count=55
    )
    assert normalize_usage(metadata) == Usage(
        prompt_tokens=10, completion_tokens=completion, total_tokens=55, thinking_tokens=thoughts or None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_agent_usage_counts_thinking_as_completion(api: GeminiAPI, streaming: bool) -> None:
    final = candidate(types.Part(text="done"))
    final.usage_metadata = Metadata(
        prompt_token_count=10, candidates_token_count=5, thoughts_token_count=40, total_token_count=55
    )
    if streaming:
        api.reply(types.GenerateContentResponse(usage_metadata=Metadata(prompt_token_count=10)), final, streaming=True)
    else:
        api.reply(final)
    agent = Agent("test_agent", config=api.config.copy(streaming=streaming))

    reply = await agent.ask("Hello")

    expected = Usage(prompt_tokens=10, completion_tokens=45, total_tokens=55, thinking_tokens=40)
    assert reply.response == ModelResponse(ModelMessage("done"), usage=expected)
    assert (await reply.usage()).total == expected
