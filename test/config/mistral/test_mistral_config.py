# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from dirty_equals import IsPartialDict
from mistralai.client.models import AssistantMessage, ChatCompletionChoice, GuardrailConfig

from ag2 import Context
from ag2.config import MistralConfig, ModelProvider
from ag2.config.mistral import MistralClient, MistralFilesClient
from ag2.events import ModelMessage, ModelResponse, Usage
from test.config.mistral._helpers import Exchange, complete, completion


class TestMistralConfig:
    def test_defaults(self) -> None:
        config = MistralConfig(model="mistral-small-latest")

        assert config.provider is ModelProvider.MISTRAL
        assert (config.api_key, config.server_url, config.streaming, config.temperature) == (None, None, False, None)

    def test_factories_accept_default_connection_settings(self) -> None:
        config = MistralConfig(model="mistral-small-latest")

        assert isinstance(config.create(), MistralClient)
        assert isinstance(config.create_files_client(), MistralFilesClient)

    def test_copy_overrides_without_mutating_original(self) -> None:
        config = MistralConfig(model="mistral-small-latest", temperature=0.1)

        copy = config.copy(model="mistral-large-latest", streaming=True)

        assert copy == MistralConfig(model="mistral-large-latest", streaming=True, temperature=0.1)
        assert config == MistralConfig(model="mistral-small-latest", temperature=0.1)


@pytest.mark.asyncio
class TestRequest:
    async def test_defaults_omit_tools_format_and_unset_options(
        self, mistral_config: MistralConfig, exchange: Exchange, context: Context
    ) -> None:
        exchange.responses.append(
            completion(
                ChatCompletionChoice(index=0, message=AssistantMessage(content="hi there"), finish_reason="stop")
            )
        )

        response, events = await complete(mistral_config, context)

        [request] = exchange.requests
        assert (request.method, str(request.url)) == ("POST", "https://api.mistral.ai/v1/chat/completions")
        assert request.headers["authorization"] == "Bearer test-key"
        assert json.loads(request.content) == {
            "model": "mistral-small-latest",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
        }
        assert response == ModelResponse(
            message=ModelMessage("hi there"),
            usage=Usage(prompt_tokens=10, completion_tokens=8, total_tokens=18, cache_read_input_tokens=4),
        )
        assert (response.provider, response.model, response.finish_reason) == ("mistral", "mistral-resolved", "stop")
        assert events == [ModelMessage("hi there")]

    async def test_configured_options_reach_the_api(
        self, mistral_config: MistralConfig, exchange: Exchange, context: Context
    ) -> None:
        config = mistral_config.copy(
            model="mistral-large-latest",
            server_url="https://gateway.test",
            timeout_ms=1500,
            http_headers={"X-Trace": "trace-1"},
            temperature=0,
            max_tokens=64,
            top_k=5,
            min_tokens=2,
            repetition_penalty=1.1,
            logprobs=True,
            top_logprobs=3,
            service_tier="auto",
            prediction={"type": "content", "content": "def f():"},
            guardrails=[GuardrailConfig(block_on_error=True)],
            parallel_tool_calls=False,
        )
        exchange.responses.append(completion())

        await complete(config, context)

        [request] = exchange.requests
        assert str(request.url) == "https://gateway.test/v1/chat/completions"
        assert request.headers["X-Trace"] == "trace-1"
        assert request.extensions == IsPartialDict({"timeout": IsPartialDict({"read": 1.5})})
        assert json.loads(request.content) == {
            "model": "mistral-large-latest",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "temperature": 0,
            "max_tokens": 64,
            "top_k": 5,
            "min_tokens": 2,
            "repetition_penalty": 1.1,
            "logprobs": True,
            "top_logprobs": 3,
            "service_tier": "auto",
            "prediction": {"type": "content", "content": "def f():"},
            "guardrails": [{"block_on_error": True}],
            "parallel_tool_calls": False,
        }

    async def test_none_options_are_dropped_but_zero_is_preserved(
        self, mistral_config: MistralConfig, exchange: Exchange, context: Context
    ) -> None:
        exchange.responses.append(completion())

        await complete(mistral_config.copy(temperature=None, max_tokens=0), context)

        [request] = exchange.requests
        assert json.loads(request.content) == {
            "model": "mistral-small-latest",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "max_tokens": 0,
        }
