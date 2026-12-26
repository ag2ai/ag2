# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from xai_sdk.proto import usage_pb2

from ag2.config.xai.mappers import normalize_usage
from ag2.events import Usage


@pytest.mark.parametrize("raw", [None, usage_pb2.SamplingUsage()], ids=["missing", "zero"])
def test_empty_usage(raw: usage_pb2.SamplingUsage | None) -> None:
    result = normalize_usage(raw)

    assert result == Usage()
    assert not result


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param(
            usage_pb2.SamplingUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            id="basic",
        ),
        pytest.param(
            usage_pb2.SamplingUsage(
                prompt_tokens=10, completion_tokens=5, total_tokens=15, cached_prompt_text_tokens=4
            ),
            Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, cache_read_input_tokens=4),
            id="cached-input",
        ),
        pytest.param(
            usage_pb2.SamplingUsage(prompt_tokens=204, completion_tokens=32, total_tokens=536, reasoning_tokens=300),
            Usage(prompt_tokens=204, completion_tokens=332, total_tokens=536, thinking_tokens=300),
            id="reasoning-included-in-completion",
        ),
        pytest.param(
            usage_pb2.SamplingUsage(prompt_tokens=10, total_tokens=50, reasoning_tokens=40),
            Usage(prompt_tokens=10, completion_tokens=40, total_tokens=50, thinking_tokens=40),
            id="reasoning-only",
        ),
    ],
)
def test_normalize_usage(raw: usage_pb2.SamplingUsage, expected: Usage) -> None:
    assert normalize_usage(raw) == expected
