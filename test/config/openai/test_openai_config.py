# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import httpx2
import pytest
from dirty_equals import IsPartialDict

from ag2 import Context
from ag2.config import OpenAICompletionsConfig, OpenAIResponsesConfig
from ag2.config.config import ModelProvider
from ag2.config.openai import OpenAIClient, OpenAIResponsesClient

from ._helpers import MockAPI, ask_client, completion


@pytest.mark.parametrize(
    ("config_class", "client_class"),
    [(OpenAICompletionsConfig, OpenAIClient), (OpenAIResponsesConfig, OpenAIResponsesClient)],
)
def test_create_and_copy(
    config_class: type[OpenAICompletionsConfig] | type[OpenAIResponsesConfig],
    client_class: type[OpenAIClient] | type[OpenAIResponsesClient],
) -> None:
    config = config_class(model="gpt-5", api_key="key", temperature=0.2)
    copy = config.copy()
    assert copy == config
    assert copy is not config
    assert config.provider is ModelProvider.OPENAI
    assert isinstance(config.create(), client_class)
    changed = config.copy(model="gpt-5-mini", temperature=0.8, streaming=True, api_key=None)
    assert changed == config_class(model="gpt-5-mini", temperature=0.8, streaming=True)
    assert config == config_class(model="gpt-5", api_key="key", temperature=0.2)


def test_copy_overrides_reasoning() -> None:
    config = OpenAIResponsesConfig(model="gpt-5", reasoning={"effort": "low"})
    copied = config.copy(reasoning={"effort": "high", "summary": "auto"})
    assert copied == OpenAIResponsesConfig(model="gpt-5", reasoning={"effort": "high", "summary": "auto"})
    assert config == OpenAIResponsesConfig(model="gpt-5", reasoning={"effort": "low"})


@pytest.mark.asyncio
async def test_copied_extra_body_reaches_compatible_endpoint(context: Context) -> None:
    api = MockAPI(httpx2.Response(200, json=completion()))
    async with api.client() as http:
        original = OpenAICompletionsConfig(
            model="test-model",
            api_key="test-key",
            base_url="https://compatible.test/v1",
            http_client=http,
            default_query={"version": "2"},
            default_headers={"X-Test": "sent"},
        )
        config = original.copy(extra_body={"chat_template_kwargs": {"enable_thinking": True}, "reasoning_split": True})
        await ask_client(config.create(), context)
    assert original.extra_body is None
    [request] = api.requests
    assert (request.method, str(request.url)) == ("POST", "https://compatible.test/v1/chat/completions?version=2")
    assert dict(request.headers) == IsPartialDict({"x-test": "sent", "authorization": "Bearer test-key"})
    assert api.body == IsPartialDict({"chat_template_kwargs": {"enable_thinking": True}, "reasoning_split": True})
