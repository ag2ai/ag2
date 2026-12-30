# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context
from ag2.config import DashScopeConfig, ModelProvider
from ag2.config.dashscope.mappers import normalize_usage
from ag2.events import ModelMessage, ModelResponse, MultipartModelMessage, Usage
from test.config.dashscope._helpers import ask, payload, serve


class TestDashScopeConfig:
    def test_defaults(self) -> None:
        config = DashScopeConfig(model="qwen-plus")

        assert config.provider is ModelProvider.DASHSCOPE
        assert config.base_url == "https://dashscope-intl.aliyuncs.com/api/v1"
        assert config.api_key is None
        assert config.streaming is False

    def test_copy_without_overrides_returns_new_equal_instance(self) -> None:
        config = DashScopeConfig(model="qwen-plus", temperature=0.2, streaming=True)

        copied = config.copy()

        assert copied == config
        assert copied is not config

    def test_copy_applies_overrides_without_mutating_original(self) -> None:
        config = DashScopeConfig(model="qwen-plus", temperature=0.2, seed=7)

        copied = config.copy(model="qwen-max", temperature=0.8, streaming=True)

        assert copied == DashScopeConfig(model="qwen-max", temperature=0.8, streaming=True, seed=7)
        assert config == DashScopeConfig(model="qwen-plus", temperature=0.2, seed=7)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["non-streaming", "streaming"])
class TestDashScopeClient:
    async def test_generation_options(self, context: Context, streaming: bool) -> None:
        context.prompt = ["Be concise.", "Answer in English."]
        async with serve(payload("A dog."), streaming=streaming) as server:
            config = server.config("qwen-plus").copy(
                temperature=0.0,
                top_p=0.7,
                max_tokens=50,
                stop=["END", "STOP"],
                seed=42,
                frequency_penalty=0.1,
                presence_penalty=0.2,
            )
            result = await ask(config, context)

        assert server.requests == [
            {
                "model": "qwen-plus",
                "input": {
                    "messages": [
                        {"role": "system", "content": "Be concise."},
                        {"role": "system", "content": "Answer in English."},
                        {"role": "user", "content": "Describe"},
                    ]
                },
                "parameters": {
                    "result_format": "message",
                    "temperature": 0.0,
                    "top_p": 0.7,
                    "max_tokens": 50,
                    "stop": ["END", "STOP"],
                    "seed": 42,
                    "frequency_penalty": 0.1,
                    "presence_penalty": 0.2,
                    **({"incremental_output": True} if streaming else {}),
                },
            }
        ]
        assert result.message == ModelMessage("A dog.")
        assert (result.model, result.provider, result.finish_reason) == ("qwen-plus", "dashscope", "stop")

    @pytest.mark.parametrize(
        ("reported_total", "expected_total"),
        [
            pytest.param(None, 1326, id="missing-total"),
            pytest.param(0, 1326, id="zero-total"),
            pytest.param(1300, 1326, id="undersized-total"),
            pytest.param(1500, 1500, id="larger-total"),
        ],
    )
    async def test_usage_total_is_at_least_input_plus_output(
        self, context: Context, streaming: bool, reported_total: int | None, expected_total: int
    ) -> None:
        usage = {"input_tokens": 1271, "output_tokens": 55, "image_tokens": 1247}
        if reported_total is not None:
            usage["total_tokens"] = reported_total

        async with serve(payload([{"text": "A dog."}], usage=usage), streaming=streaming) as server:
            result = await ask(server.config(), context)

        assert result == ModelResponse(
            ModelMessage("A dog.") if streaming else MultipartModelMessage(["A dog."]),
            usage=Usage(prompt_tokens=1271, completion_tokens=55, total_tokens=expected_total),
        )

    async def test_provider_error(self, context: Context, streaming: bool) -> None:
        error: dict[str, object] = {"request_id": "offline", "code": "InvalidParameter", "message": "invalid input"}
        async with serve(error, streaming=streaming, status=400) as server:
            with pytest.raises(RuntimeError, match="DashScope error: InvalidParameter - invalid input"):
                await ask(server.config(), context)


def test_missing_usage_is_unknown() -> None:
    assert normalize_usage(None) == Usage()
