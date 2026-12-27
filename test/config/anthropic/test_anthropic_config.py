# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Literal

import pytest

from ag2.config import AnthropicConfig
from ag2.config.anthropic import AnthropicClient
from ag2.config.config import ModelProvider


def test_defaults_and_client_creation() -> None:
    config = AnthropicConfig(model="claude-sonnet-5", api_key="test")

    assert config.provider is ModelProvider.ANTHROPIC
    assert config.max_tokens == 4096
    assert config.speed is None
    assert config.extra_body is None
    assert config.open_telemetry is None
    assert isinstance(config.create(), AnthropicClient)


def test_copy_without_overrides_returns_new_equal_instance() -> None:
    config = AnthropicConfig(model="claude-sonnet-5", max_tokens=2048, streaming=True)

    copied = config.copy()

    assert copied == config
    assert copied is not config


@pytest.mark.parametrize("speed", ["standard", "fast", None])
def test_copy_applies_overrides_without_mutating_original(speed: Literal["standard", "fast"] | None) -> None:
    config = AnthropicConfig(model="claude-sonnet-5", api_key="test", max_tokens=2048, speed="fast")
    extra = {"thinking": {"type": "enabled", "budget_tokens": 5000}}

    copied = config.copy(
        model="claude-haiku-4-5",
        max_tokens=8192,
        streaming=True,
        api_key=None,
        speed=speed,
        extra_body=extra,
        open_telemetry=False,
    )

    assert copied == AnthropicConfig(
        model="claude-haiku-4-5",
        max_tokens=8192,
        streaming=True,
        speed=speed,
        extra_body=extra,
        open_telemetry=False,
    )
    assert config == AnthropicConfig(model="claude-sonnet-5", api_key="test", max_tokens=2048, speed="fast")
