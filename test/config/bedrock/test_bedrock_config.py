# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from typing import get_type_hints

import pytest
from botocore.exceptions import ClientError, ParamValidationError, ReadTimeoutError
from dirty_equals import IsPartialDict, IsStr
from pydantic import TypeAdapter, ValidationError

from ag2 import Context
from ag2.config import BedrockConfig, ModelProvider
from ag2.config.bedrock import BedrockClient
from ag2.config.bedrock.config import BedrockConfigOverrides
from ag2.testing import Gate
from test.config.bedrock._helpers import FakeBedrock, ask


def test_defaults() -> None:
    config = BedrockConfig(model="m1")

    assert config.provider is ModelProvider.BEDROCK
    assert config.streaming is False
    assert config.region_name is None
    assert config.profile_name is None
    assert config.max_tokens is None
    assert config.temperature is None
    assert config.timeout is None
    assert config.max_retries is None


@pytest.mark.parametrize("config_type", [BedrockConfig, BedrockConfigOverrides])
@pytest.mark.parametrize("field", ["guardrail_config", "performance_config"])
def test_runtime_hints_accept_optional_string_keyed_options(
    config_type: type[BedrockConfig] | type[BedrockConfigOverrides], field: str
) -> None:
    options: TypeAdapter[dict[str, object] | None] = TypeAdapter(get_type_hints(config_type)[field])
    values = {"name": "example", "count": 3, "nested": {"enabled": True}, "extra": None}

    assert options.validate_python(None, strict=True) is None
    assert options.validate_python(values, strict=True) == values
    with pytest.raises(ValidationError):
        options.validate_python({1: "invalid key"}, strict=True)


def test_copy_without_overrides_returns_equal_new_instance() -> None:
    config = BedrockConfig(model="m1", region_name="us-east-1")

    copied = config.copy()

    assert copied == config
    assert copied is not config


def test_copy_applies_overrides_without_mutating_original() -> None:
    config = BedrockConfig(model="m1", temperature=0.1)

    copied = config.copy(temperature=0.9, streaming=True)

    assert copied == BedrockConfig(model="m1", temperature=0.9, streaming=True)
    assert config == BedrockConfig(model="m1", temperature=0.1)


def test_create_returns_bedrock_client() -> None:
    assert isinstance(BedrockConfig(model="m1", region_name="us-east-1").create(), BedrockClient)


def test_client_requires_model_options() -> None:
    with pytest.raises(TypeError, match="requires create_options with a model"):
        BedrockClient()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
class TestRequestFields:
    async def test_inference_params(self, bedrock: FakeBedrock, context: Context, streaming: bool) -> None:
        await ask(
            bedrock.config(streaming=streaming, max_tokens=512, temperature=0.0, top_p=0.9, stop_sequences=["STOP"]),
            context,
        )

        assert bedrock.body == IsPartialDict({
            "inferenceConfig": {"maxTokens": 512, "temperature": 0.0, "topP": 0.9, "stopSequences": ["STOP"]},
        })

    async def test_additional_request_fields(self, bedrock: FakeBedrock, context: Context, streaming: bool) -> None:
        await ask(
            bedrock.config(
                streaming=streaming,
                additional_model_request_fields={"top_k": 40},
                additional_model_response_field_paths=["/stop_sequence"],
                guardrail_config={"guardrailIdentifier": "g1", "guardrailVersion": "1"},
                performance_config={"latency": "optimized"},
                request_metadata={"team": "research"},
            ),
            context,
        )

        assert bedrock.body == IsPartialDict({
            "additionalModelRequestFields": {"top_k": 40},
            "additionalModelResponseFieldPaths": ["/stop_sequence"],
            "guardrailConfig": {"guardrailIdentifier": "g1", "guardrailVersion": "1"},
            "performanceConfig": {"latency": "optimized"},
            "requestMetadata": {"team": "research"},
        })


@pytest.mark.asyncio
class TestGuardrail:
    async def test_streaming_guardrail_mode_is_sent_to_converse_stream(
        self, bedrock: FakeBedrock, context: Context
    ) -> None:
        guardrail = {"guardrailIdentifier": "g1", "guardrailVersion": "1", "streamProcessingMode": "async"}
        await ask(bedrock.config(streaming=True, guardrail_config=guardrail), context)

        assert bedrock.body == IsPartialDict({"guardrailConfig": guardrail})

    async def test_streaming_guardrail_mode_is_rejected_for_converse(
        self, bedrock: FakeBedrock, context: Context
    ) -> None:
        guardrail = {"guardrailIdentifier": "g1", "guardrailVersion": "1", "streamProcessingMode": "async"}
        with pytest.raises(ParamValidationError, match="streamProcessingMode"):
            await ask(bedrock.config(guardrail_config=guardrail), context)

        assert not bedrock.requests


@pytest.mark.asyncio
class TestConnection:
    async def test_explicit_keys_and_region_sign_the_request(self, bedrock: FakeBedrock, context: Context) -> None:
        await ask(bedrock.config(aws_session_token="session-token", region_name="eu-west-1"), context)

        [request] = bedrock.requests
        assert dict(request.headers) == IsPartialDict({
            "Authorization": IsStr(
                regex=r"AWS4-HMAC-SHA256 Credential=AKIDTEST/\d{8}/eu-west-1/bedrock/aws4_request, .+"
            ),
            "X-Amz-Security-Token": "session-token",
        })

    async def test_zero_max_retries_makes_a_single_attempt(self, bedrock: FakeBedrock, context: Context) -> None:
        bedrock.status = 500

        with pytest.raises(ClientError, match="boom"):
            # Bound a regression to avoid waiting through botocore's default retry budget.
            await asyncio.wait_for(ask(bedrock.config(max_retries=0), context), 2)

        assert len(bedrock.requests) == 1

    async def test_timeout_bounds_the_read(self, bedrock: FakeBedrock, context: Context) -> None:
        bedrock.gate = Gate()

        with pytest.raises(ReadTimeoutError):
            await asyncio.wait_for(ask(bedrock.config(timeout=0.05, max_retries=0), context), 2)

        assert len(bedrock.requests) == 1
