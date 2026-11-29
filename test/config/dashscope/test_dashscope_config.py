# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import AsyncMock, patch

import pytest
from dashscope.api_entities.dashscope_response import DashScopeAPIResponse, MultiModalConversationResponse
from fast_depends.use import SerializerCls

from ag2.config import DashScopeConfig
from ag2.config.dashscope import DashScopeClient
from ag2.context import ConversationContext
from ag2.events import ModelRequest, Usage
from ag2.stream import MemoryStream


def test_copy_without_overrides_returns_new_equal_instance() -> None:
    config = DashScopeConfig(model="qwen-plus", temperature=0.2, streaming=True)

    copied = config.copy()

    assert copied == config
    assert copied is not config


def test_copy_applies_overrides_without_mutating_original() -> None:
    config = DashScopeConfig(model="qwen-plus", temperature=0.2, streaming=False)

    copied = config.copy(model="qwen-max", temperature=0.8, streaming=True)

    assert copied.model == "qwen-max"
    assert copied.temperature == 0.8
    assert copied.streaming is True

    assert config.model == "qwen-plus"
    assert config.temperature == 0.2
    assert config.streaming is False


def test_create_returns_dashscope_client() -> None:
    config = DashScopeConfig(model="qwen-plus", api_key="test-key")
    client = config.create()

    assert isinstance(client, DashScopeClient)


def test_defaults() -> None:
    config = DashScopeConfig(model="qwen-plus")
    assert config.base_url == "https://dashscope-intl.aliyuncs.com/api/v1"
    assert config.api_key is None
    assert config.streaming is False
    assert config.temperature is None
    assert config.max_tokens is None


def test_base_url_can_be_overridden() -> None:
    config = DashScopeConfig(model="qwen-plus", base_url="https://dashscope.aliyuncs.com/api/v1")
    assert config.base_url == "https://dashscope.aliyuncs.com/api/v1"


@pytest.mark.asyncio
async def test_usage_total_defaults_to_input_plus_output() -> None:
    api = DashScopeAPIResponse(
        status_code=200,
        request_id="r",
        code="",
        message="",
        output={
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": [{"text": "A dog."}]}}]
        },
        usage={"input_tokens": 1271, "output_tokens": 55, "image_tokens": 1247},
    )
    response = MultiModalConversationResponse.from_api_response(api)
    client = DashScopeConfig(model="qwen-vl-max", api_key="k").create()
    context = ConversationContext(stream=MemoryStream())

    with patch("ag2.config.dashscope.dashscope_client.AioMultiModalConversation") as sdk:
        sdk.call = AsyncMock(return_value=response)
        result = await client(
            [ModelRequest.ensure_request(["describe"])],
            context,
            tools=(),
            response_schema=None,
            serializer=SerializerCls,
        )

    assert result.usage == Usage(prompt_tokens=1271, completion_tokens=55, total_tokens=1326)
