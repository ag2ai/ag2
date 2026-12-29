# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import inspect
import warnings

import httpx2
import pytest
from dirty_equals import IsPartialDict

from ag2 import Agent
from ag2.config import OpenAICompletionsConfig, OpenAIConfig, OpenAIResponsesConfig
from ag2.config.input_acceptance import accepts_input, input_modalities
from ag2.config.openai import OpenAICompletionsConfig as ProviderCompletionsConfig
from ag2.config.openai import OpenAIConfig as ProviderConfig
from ag2.events import BinaryInput, BinaryType

from ._helpers import MockAPI, completion, message, response


def test_public_openai_config_aliases() -> None:
    assert OpenAIConfig is ProviderConfig is OpenAIResponsesConfig
    assert OpenAICompletionsConfig is ProviderCompletionsConfig
    with pytest.raises(TypeError, match="max_completion_tokens"):
        inspect.signature(OpenAIConfig).bind("test-model", max_completion_tokens=20)


@pytest.mark.parametrize("config_class", [OpenAICompletionsConfig, OpenAIConfig])
def test_configs_do_not_warn(config_class: type[OpenAICompletionsConfig] | type[OpenAIResponsesConfig]) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        config = config_class("test-model", api_key="test")
        copied = config.copy(model="other-model")
        config.create()
        copied.create()
    assert not caught
    assert type(copied) is config_class
    assert copied.model == "other-model"


@pytest.mark.asyncio
@pytest.mark.parametrize("chat", [True, False], ids=["completions", "default"])
async def test_openai_config_routes_to_the_bound_api(chat: bool) -> None:
    api = MockAPI(httpx2.Response(200, json=completion("Hello") if chat else response(message("Hello"))))
    async with api.client() as http:
        if chat:
            config: OpenAICompletionsConfig | OpenAIConfig = OpenAICompletionsConfig(
                "test-model",
                api_key="test",
                http_client=http,
                max_completion_tokens=20,
                extra_body={"extra_option": True},
            )
        else:
            config = OpenAIConfig("test-model", api_key="test", http_client=http, max_output_tokens=20)
        reply = await Agent("test", config=config).ask("Hi")
    assert reply.body == "Hello"
    [request] = api.requests
    assert (request.method, request.url.path) == ("POST", "/v1/chat/completions" if chat else "/v1/responses")
    options = {"max_completion_tokens": 20, "extra_option": True} if chat else {"max_output_tokens": 20}
    assert api.body == IsPartialDict({"model": "test-model", **options})


@pytest.mark.parametrize("config_class", [OpenAICompletionsConfig, OpenAIConfig])
def test_input_acceptance_follows_the_bound_api(
    config_class: type[OpenAICompletionsConfig] | type[OpenAIResponsesConfig],
) -> None:
    config = config_class("test-model")
    assert input_modalities(config) == {"image": True, "audio": True, "video": False, "pdf": True}
    assert accepts_input(config, "user", BinaryInput(b"audio", media_type="audio/wav", kind=BinaryType.AUDIO))
