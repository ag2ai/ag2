# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import httpx2
import pytest
from openai.types.completion_usage import CompletionTokensDetails, CompletionUsage, PromptTokensDetails
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails, ResponseUsage

from ag2 import Context
from ag2.config import OpenAICompletionsConfig, OpenAIResponsesConfig
from ag2.config.openai.mappers import normalize_responses_usage, normalize_usage
from ag2.events import ModelMessage, ModelResponse, Usage

from ._helpers import MockAPI, ask_client, completion, message, response


@pytest.mark.asyncio
class TestMissingUsage:
    async def test_chat_completion_omits_usage(self, context: Context) -> None:
        payload = completion("Hello")
        del payload["usage"]
        api = MockAPI(httpx2.Response(200, json=payload))
        async with api.client() as http:
            config = OpenAICompletionsConfig(model="test-model", api_key="test", http_client=http)
            result = await ask_client(config.create(), context)

        assert result == ModelResponse(ModelMessage("Hello"), usage=Usage())

    async def test_responses_returns_null_usage(self, context: Context) -> None:
        api = MockAPI(httpx2.Response(200, json=response(message("Hello"), usage=None)))
        async with api.client() as http:
            config = OpenAIResponsesConfig(model="gpt-5", api_key="test", http_client=http)
            result = await ask_client(config.create(), context)

        assert result == ModelResponse(ModelMessage("Hello"), usage=Usage())


@pytest.mark.parametrize(
    ("prompt", "completion", "read", "write", "thinking"),
    [
        (None, None, None, None, None),
        (PromptTokensDetails(cached_tokens=0), None, 0, None, None),
        (PromptTokensDetails(cached_tokens=80), None, 80, None, None),
        (None, CompletionTokensDetails(reasoning_tokens=15), None, None, 15),
        (PromptTokensDetails(cached_tokens=0, cache_write_tokens=0), None, 0, 0, None),
        (PromptTokensDetails(cached_tokens=0, cache_write_tokens=80), None, 0, 80, None),
        (
            PromptTokensDetails(cached_tokens=60, cache_write_tokens=40),
            CompletionTokensDetails(reasoning_tokens=15),
            60,
            40,
            15,
        ),
    ],
)
def test_chat_token_details(
    prompt: PromptTokensDetails | None,
    completion: CompletionTokensDetails | None,
    read: int | None,
    write: int | None,
    thinking: int | None,
) -> None:
    usage = CompletionUsage(
        prompt_tokens=100,
        completion_tokens=20,
        total_tokens=120,
        prompt_tokens_details=prompt,
        completion_tokens_details=completion,
    )
    assert normalize_usage(usage) == Usage(
        prompt_tokens=100,
        completion_tokens=20,
        total_tokens=120,
        cache_read_input_tokens=read,
        cache_creation_input_tokens=write,
        thinking_tokens=thinking,
    )


@pytest.mark.parametrize(("read", "write", "thinking"), [(0, 0, 0), (80, 0, 0), (0, 80, 0), (0, 0, 10), (60, 40, 15)])
def test_responses_token_details(read: int, write: int, thinking: int) -> None:
    usage = ResponseUsage(
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
        input_tokens_details=InputTokensDetails(cached_tokens=read, cache_write_tokens=write),
        output_tokens_details=OutputTokensDetails(reasoning_tokens=thinking),
    )
    assert normalize_responses_usage(usage) == Usage(
        prompt_tokens=100,
        completion_tokens=20,
        total_tokens=120,
        cache_read_input_tokens=read,
        cache_creation_input_tokens=write,
        thinking_tokens=thinking,
    )
