# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import httpx2
import pytest
from dirty_equals import IsPartialDict

from ag2 import Context
from ag2.config import OpenAICompletionsConfig, OpenAIResponsesConfig

from ._helpers import MockAPI, ask_client, completion, response


@pytest.mark.asyncio
@pytest.mark.parametrize("chat", [True, False], ids=["completions", "responses"])
class TestPromptCache:
    @pytest.mark.parametrize("empty", [False, True])
    async def test_unset_and_empty_options_are_omitted(self, context: Context, chat: bool, empty: bool) -> None:
        api = MockAPI(httpx2.Response(200, json=completion() if chat else response()))
        async with api.client() as http:
            config_type = OpenAICompletionsConfig if chat else OpenAIResponsesConfig
            config = config_type(model="test-model", api_key="test", http_client=http)
            if empty:
                config = config.copy(prompt_cache_options={})
            await ask_client(config.create(), context)
        assert {"prompt_cache_options", "prompt_cache_key", "user"}.isdisjoint(api.body)

    @pytest.mark.parametrize(
        ("options", "expected"),
        [
            ("key", {"prompt_cache_key": "checkout-agent"}),
            ("user", {"prompt_cache_key": "checkout-agent", "user": "u-42"}),
            ("mode", {"prompt_cache_key": "checkout-agent", "prompt_cache_options": {"mode": "explicit"}}),
            ("ttl", {"prompt_cache_options": {"ttl": "30m"}}),
            ("both", {"prompt_cache_options": {"mode": "explicit", "ttl": "30m"}}),
        ],
    )
    async def test_copy_preserves_independent_cache_and_user_settings(
        self, context: Context, chat: bool, options: str, expected: dict[str, object]
    ) -> None:
        api = MockAPI(httpx2.Response(200, json=completion() if chat else response()))
        async with api.client() as http:
            config_type = OpenAICompletionsConfig if chat else OpenAIResponsesConfig
            config = config_type(model="test-model", api_key="test", http_client=http)
            if options == "key":
                config = config.copy(prompt_cache_key="checkout-agent")
            elif options == "user":
                config = config.copy(prompt_cache_key="checkout-agent", user="u-42")
            elif options == "mode":
                config = config.copy(prompt_cache_key="checkout-agent", prompt_cache_options={"mode": "explicit"})
            elif options == "ttl":
                config = config.copy(prompt_cache_options={"ttl": "30m"})
            elif options == "both":
                config = config.copy(prompt_cache_options={"mode": "explicit", "ttl": "30m"})
            await ask_client(config.create(), context)
        assert {
            key: value for key, value in api.body.items() if key in {"prompt_cache_key", "user", "prompt_cache_options"}
        } == expected


@pytest.mark.asyncio
async def test_twelve_hour_retention_reaches_responses(
    context: Context, responses_config: OpenAIResponsesConfig, responses_api: MockAPI
) -> None:
    await ask_client(responses_config.copy(prompt_cache_options={"ttl": "12h"}).create(), context)
    assert responses_api.body == IsPartialDict({"prompt_cache_options": {"ttl": "12h"}})
