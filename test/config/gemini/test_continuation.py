# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from google.genai import types

from ag2 import Agent
from ag2.config import GeminiConfig, VertexAIConfig
from ag2.events import ModelMessage, ModelResponse, Usage

from ._helpers import GeminiAPI


def _hop(
    text: str, *, finish: types.FinishReason, token: bytes | None, prompt: int, candidates: int
) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=[types.Part(text=text)]),
                finish_reason=finish,
                continuation_token=token,
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt, candidates_token_count=candidates, total_token_count=prompt + candidates
        ),
    )


@pytest.mark.parametrize("config", [GeminiConfig(model="m"), VertexAIConfig(model="m")])
def test_copy_overrides_automatic_continuation(config: GeminiConfig | VertexAIConfig) -> None:
    copied = config.copy(automatic_continuation=False)
    assert copied.automatic_continuation is False
    assert config.automatic_continuation is None


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("automatic_continuation", [None, True, False])
async def test_continuation_token_and_billed_usage(
    api: GeminiAPI, streaming: bool, automatic_continuation: bool | None
) -> None:
    api.reply(
        _hop("The answer ", finish=types.FinishReason.CONTINUATION, token=b"resume-here", prompt=10, candidates=4),
        streaming=streaming,
    )
    if automatic_continuation is not False:
        api.reply(
            _hop("is 42.", finish=types.FinishReason.STOP, token=None, prompt=12, candidates=3), streaming=streaming
        )
    config = api.config.copy(streaming=streaming, automatic_continuation=automatic_continuation)

    reply = await Agent("test_agent", config=config).ask("Hello")

    tokens = [json.loads(r.content).get("continuationToken") for r in api.requests]
    if automatic_continuation is False:
        assert tokens == [None]
        assert reply.response.finish_reason == "continuation"
        assert reply.response == ModelResponse(
            ModelMessage("The answer "), usage=Usage(prompt_tokens=10, completion_tokens=4, total_tokens=14)
        )
    else:
        assert tokens == [None, "cmVzdW1lLWhlcmU="]
        assert reply.response.finish_reason == "stop"
        assert reply.response == ModelResponse(
            ModelMessage("The answer is 42."), usage=Usage(prompt_tokens=22, completion_tokens=7, total_tokens=29)
        )
