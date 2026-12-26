# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from mistralai.client.models import PromptTokensDetails, UsageInfo

from ag2.config.mistral.mappers import normalize_usage
from ag2.events import Usage


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param(None, Usage(), id="missing-usage"),
        pytest.param(UsageInfo(prompt_tokens=None, completion_tokens=None, total_tokens=None), Usage(), id="all-null"),
        pytest.param(
            UsageInfo(prompt_tokens=10, completion_tokens=5, total_tokens=20),
            Usage(prompt_tokens=10, completion_tokens=5, total_tokens=20),
            id="reported-total-takes-priority",
        ),
        pytest.param(
            UsageInfo(prompt_tokens=10, completion_tokens=5, total_tokens=None),
            Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            id="derive-null-total",
        ),
        pytest.param(
            UsageInfo(prompt_tokens=None, completion_tokens=5, total_tokens=None),
            Usage(completion_tokens=5, total_tokens=5),
            id="derive-partial-total",
        ),
        pytest.param(
            UsageInfo.model_validate({"prompt_tokens": 10, "completion_tokens": 5}),
            Usage(prompt_tokens=10, completion_tokens=5, total_tokens=0),
            id="omitted-total-uses-sdk-default",
        ),
    ],
)
def test_normalize_usage(raw: UsageInfo | None, expected: Usage) -> None:
    assert normalize_usage(raw) == expected


@pytest.mark.parametrize("cached", [None, 0, 6])
def test_cache_details(cached: int | None) -> None:
    raw = UsageInfo(
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=cached),
    )

    assert normalize_usage(raw) == Usage(
        prompt_tokens=10, completion_tokens=5, total_tokens=15, cache_read_input_tokens=cached
    )


def test_null_cache_details() -> None:
    raw = UsageInfo.model_validate({
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "total_tokens": 2,
        "prompt_tokens_details": None,
    })

    assert normalize_usage(raw) == Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2)
