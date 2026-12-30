# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import httpx2
import pytest
from google.genai import types

from ag2 import Context
from ag2.config import GeminiConfig
from ag2.events import ModelMessage, ModelResponse, Usage

from ._helpers import GeminiAPI, candidate, generate


@pytest.mark.asyncio
@pytest.mark.parametrize("vertex", [False, True])
async def test_set_version_reaches_generate_content(api: GeminiAPI, context: Context, vertex: bool) -> None:
    config = api.vertex.copy(api_version="v1") if vertex else api.config.copy(api_version="v1beta")
    api.reply(candidate(types.Part(text="ok")))

    assert await generate(config, context) == ModelResponse(ModelMessage("ok"))
    [request] = api.requests
    prefix = "/v1/projects/test-project/locations/us-central1/publishers/google" if vertex else "/v1beta"
    assert request.url.path == f"{prefix}/models/gemini-3.6-flash:generateContent"


def _generate(request: httpx2.Request) -> httpx2.Response:
    assert request.url.path == "/v1/models/gemini-3.6-flash:generateContent"
    return httpx2.Response(
        200,
        json={
            "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
        },
    )


@pytest.mark.asyncio
async def test_httpx2_client_carries_the_request(context: Context) -> None:
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(_generate)) as http_client:
        response = await generate(
            GeminiConfig(model="gemini-3.6-flash", api_key="test", http_client=http_client), context
        )
    assert response == ModelResponse(
        ModelMessage("ok"), usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2)
    )
    assert response.finish_reason == "stop"
