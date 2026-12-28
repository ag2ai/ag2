# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import inspect
import json
import os
import subprocess
import sys

import httpx
import pytest
from dirty_equals import IsPartialDict
from zai.core import ZaiError

from ag2 import Agent, Context
from ag2.config import ZAIConfig
from ag2.config.config import ModelProvider
from ag2.config.zai import ZAIClient, ZAIFilesClient
from test.config.zai._helpers import Exchange, complete, completion, delta, stream


def test_defaults_and_factories(zai_config: ZAIConfig) -> None:
    config = ZAIConfig(model="glm-5.2")

    assert config.provider is ModelProvider.ZAI
    assert (config.model, config.api_key, config.base_url) == ("glm-5.2", None, None)
    assert (config.streaming, config.max_retries, config.disable_token_cache) == (False, 3, True)
    assert isinstance(config.create(), ZAIClient)
    assert isinstance(zai_config.create_files_client(), ZAIFilesClient)


async def check_missing_key() -> None:
    config = ZAIConfig(model="glm-5.2", base_url="offline://test", max_retries=0)
    with pytest.raises(ZaiError, match="api_key not provided"):
        config.create_files_client()
    with pytest.raises(ZaiError, match="api_key not provided"):
        await Agent("assistant", config=config).ask("hello")


def test_chat_and_files_require_a_key_without_environment_defaults() -> None:
    env = os.environ.copy()
    env.pop("ZAI_API_KEY", None)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import asyncio; from test.config.zai.test_zai_config import check_missing_key; asyncio.run(check_missing_key())",
        ],
        env=env,
        check=True,
    )


def test_copy_preserves_original_and_applies_overrides() -> None:
    config = ZAIConfig(model="glm-5.2", temperature=0.2)

    copied = config.copy()
    changed = config.copy(model="glm-5.1", temperature=0.7)

    assert copied is not config
    assert copied == config == ZAIConfig(model="glm-5.2", temperature=0.2)
    assert changed == ZAIConfig(model="glm-5.1", temperature=0.7)


@pytest.mark.parametrize("penalty", ["frequency_penalty", "presence_penalty"])
def test_unsupported_penalties_are_rejected(penalty: str) -> None:
    with pytest.raises(TypeError, match=penalty):
        inspect.signature(ZAIConfig).bind(model="glm-5.2", **{penalty: 0.1})


@pytest.mark.asyncio
class TestChatRequests:
    async def test_generation_options_reach_sdk_request(
        self, zai_config: ZAIConfig, exchange: Exchange, context: Context
    ) -> None:
        exchange.responses.append(stream(delta(content="done", finish_reason="stop")))
        config = zai_config.copy(
            streaming=True,
            max_tokens=100,
            temperature=0.2,
            top_p=0.9,
            stop=["END"],
            seed=42,
            tool_choice="auto",
            request_id="req-1",
            user_id="user-1",
            do_sample=True,
            meta={"trace": "abc"},
            sensitive_word_check={"type": "ALL"},
            extra={"target": {"language": "python", "path": "main.py"}},
            timeout=12.0,
            request_timeout=30.0,
            watermark_enabled=False,
            tool_stream=True,
            reasoning_effort="high",
            extra_headers={"x-trace-id": "abc"},
        )

        response = await complete(config, context)

        assert response.content == "done"
        [request] = exchange.requests
        assert request.method == "POST"
        assert request.url.path.endswith("/chat/completions")
        assert request.headers["authorization"] == "Bearer test-key"
        assert request.headers["x-trace-id"] == "abc"
        assert request.extensions["timeout"] == httpx.Timeout(30).as_dict()
        assert json.loads(request.content) == {
            "model": "glm-5.2",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "max_tokens": 100,
            "temperature": 0.2,
            "top_p": 0.9,
            "stop": ["END"],
            "seed": 42,
            "tool_choice": "auto",
            "request_id": "req-1",
            "user_id": "user-1",
            "do_sample": True,
            "meta": {"trace": "abc"},
            "sensitive_word_check": {"type": "ALL"},
            "extra": {"target": {"language": "python", "path": "main.py"}},
            "watermark_enabled": False,
            "tool_stream": True,
            "reasoning_effort": "high",
            "thinking": None,
            "response_format": None,
        }

    @pytest.mark.parametrize(
        ("thinking", "extra", "expected"),
        [(True, "disabled", "enabled"), (False, "enabled", "disabled"), (None, "disabled", "disabled")],
    )
    async def test_explicit_thinking_overrides_extra_body(
        self,
        zai_config: ZAIConfig,
        exchange: Exchange,
        context: Context,
        thinking: bool | None,
        extra: str,
        expected: str,
    ) -> None:
        exchange.responses.append(completion())
        config = zai_config.copy(
            thinking=thinking,
            extra_body={"thinking": {"type": extra}, "request_id": "abc"},
        )

        await complete(config, context)

        [request] = exchange.requests
        assert json.loads(request.content) == {
            "model": "glm-5.2",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "request_id": "abc",
            "thinking": {"type": expected},
            "response_format": None,
        }

    async def test_client_connection_options(self, zai_config: ZAIConfig, exchange: Exchange, context: Context) -> None:
        exchange.responses.append(completion())
        config = zai_config.copy(
            api_key="test-id.test-secret-for-offline-signing-only",
            base_url="https://example.test/api/paas/v4/",
            timeout=12.0,
            custom_headers={"x-test": "1"},
            disable_token_cache=False,
            source_channel="ag2-test",
        )

        await complete(config, context)

        [request] = exchange.requests
        assert request.url == "https://example.test/api/paas/v4/chat/completions"
        assert request.extensions["timeout"] == httpx.Timeout(12).as_dict()
        assert dict(request.headers) == IsPartialDict({"x-test": "1", "x-source-channel": "ag2-test"})
        assert request.headers["authorization"].startswith("Bearer eyJ")
