# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, patch

import pytest
from dashscope import AioMultiModalConversation
from dashscope.api_entities.dashscope_response import DashScopeAPIResponse, MultiModalConversationResponse
from fast_depends.pydantic import PydanticSerializer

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


async def _stream_response(
    response: MultiModalConversationResponse,
) -> AsyncGenerator[MultiModalConversationResponse]:
    yield response


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["non-streaming", "streaming"])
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
    streaming: bool, reported_total: int | None, expected_total: int
) -> None:
    usage = {"input_tokens": 1271, "output_tokens": 55, "image_tokens": 1247}
    if reported_total is not None:
        usage["total_tokens"] = reported_total

    raw_response = DashScopeAPIResponse(
        status_code=200,
        request_id="r",
        code="",
        message="",
        output={
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": [{"text": "A dog."}]}}]
        },
        usage=usage,
    )
    response = MultiModalConversationResponse.from_api_response(raw_response)
    client = DashScopeConfig(model="qwen-vl-max", api_key="k", streaming=streaming).create()
    context = ConversationContext(stream=MemoryStream())
    sdk_result = _stream_response(response) if streaming else response

    with patch.object(AioMultiModalConversation, "call", AsyncMock(return_value=sdk_result)):
        result = await client(
            [ModelRequest.ensure_request(["describe"])],
            context,
            tools=(),
            response_schema=None,
            serializer=PydanticSerializer(),
        )

    assert result.usage == Usage(prompt_tokens=1271, completion_tokens=55, total_tokens=expected_total)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["non-streaming", "streaming"])
@pytest.mark.parametrize(
    ("usage", "expected_usage"),
    [
        pytest.param(
            {"input_tokens": 1271, "output_tokens": 55, "total_tokens": None},
            Usage(prompt_tokens=1271, completion_tokens=55, total_tokens=1326),
            id="null-total",
        ),
        pytest.param(
            {"input_tokens": None, "output_tokens": 55, "total_tokens": 15},
            Usage(prompt_tokens=0, completion_tokens=55, total_tokens=55),
            id="null-input",
        ),
        pytest.param(
            {"input_tokens": 1271, "output_tokens": None, "total_tokens": 15},
            Usage(prompt_tokens=1271, completion_tokens=0, total_tokens=1271),
            id="null-output",
        ),
    ],
)
async def test_usage_null_fields_fall_back_to_zero(streaming: bool, usage: dict, expected_usage: Usage) -> None:
    raw_response = DashScopeAPIResponse(
        status_code=200,
        request_id="r",
        code="",
        message="",
        output={
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": [{"text": "A dog."}]}}]
        },
        usage=usage,
    )
    response = MultiModalConversationResponse.from_api_response(raw_response)
    client = DashScopeConfig(model="qwen-vl-max", api_key="k", streaming=streaming).create()
    context = ConversationContext(stream=MemoryStream())
    sdk_result = _stream_response(response) if streaming else response

    with patch.object(AioMultiModalConversation, "call", AsyncMock(return_value=sdk_result)):
        result = await client(
            [ModelRequest.ensure_request(["describe"])],
            context,
            tools=(),
            response_schema=None,
            serializer=PydanticSerializer(),
        )

    assert result.usage == expected_usage
