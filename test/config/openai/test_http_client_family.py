# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import httpx2
import pytest
from dirty_equals import IsPartialDict

from ag2 import Context
from ag2.config import OpenAICompletionsConfig, OpenAIResponsesConfig
from ag2.config.openai import OpenAIClient, OpenAIResponsesClient
from ag2.events import ModelMessage, ModelRequest, TextInput

from ._helpers import MockAPI, ask_client, completion, message, response


@pytest.mark.asyncio
@pytest.mark.parametrize("chat", [True, False], ids=["completions", "responses"])
async def test_custom_http_client_settings_reach_the_sdk(context: Context, chat: bool) -> None:
    api = MockAPI(httpx2.Response(200, json=completion() if chat else response(message("ok"))))
    async with httpx2.AsyncClient(
        transport=httpx2.MockTransport(api.handle), headers={"X-Custom": "value"}, timeout=httpx2.Timeout(33, connect=5)
    ) as http:
        config_type = OpenAICompletionsConfig if chat else OpenAIResponsesConfig
        config = config_type(
            model="gpt-4o", api_key="test", http_client=http, organization="org-test", project="proj-test"
        )
        reply = await ask_client(config.create(), context, messages=[ModelRequest([TextInput("capital of France?")])])
    assert reply.message == ModelMessage("ok")
    [request] = api.requests
    assert (request.method, request.url.path) == ("POST", "/v1/chat/completions" if chat else "/v1/responses")
    assert dict(request.headers) == IsPartialDict({
        "x-custom": "value",
        "openai-organization": "org-test",
        "openai-project": "proj-test",
    })
    assert request.extensions == IsPartialDict({"timeout": {"connect": 5, "read": 33, "write": 33, "pool": 33}})
    if chat:
        assert api.body == IsPartialDict({
            "model": "gpt-4o",
            "messages": [{"role": "system", "content": ""}, {"role": "user", "content": "capital of France?"}],
        })
    else:
        assert api.body == IsPartialDict({
            "model": "gpt-4o",
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "capital of France?"}]}],
        })


@pytest.mark.asyncio
@pytest.mark.parametrize("client_type", [OpenAIClient, OpenAIResponsesClient])
async def test_missing_model_fails_before_request(
    context: Context, client_type: type[OpenAIClient] | type[OpenAIResponsesClient]
) -> None:
    api = MockAPI()
    async with api.client() as http:
        client = client_type(api_key="test", http_client=http)
        with pytest.raises(ValueError, match="no model"):
            await ask_client(client, context)
    assert api.requests == []
