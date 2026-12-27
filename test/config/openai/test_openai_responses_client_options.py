# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Context
from ag2.config import OpenAIResponsesConfig
from ag2.events import ModelMessage

from ._helpers import MockAPI, ask_client


@pytest.mark.asyncio
@pytest.mark.parametrize("configured", [False, True])
async def test_only_configured_generation_options_are_sent(
    context: Context, responses_config: OpenAIResponsesConfig, responses_api: MockAPI, configured: bool
) -> None:
    context.prompt.extend(["You are a helpful assistant.", "Be brief."])
    if configured:
        responses_config = responses_config.copy(
            temperature=0.7,
            top_p=0.95,
            service_tier="auto",
            truncation="disabled",
            reasoning={"effort": "low", "summary": "auto"},
            max_output_tokens=150,
            max_tool_calls=3,
            top_logprobs=4,
            metadata={"task": "test"},
            parallel_tool_calls=False,
        )
    result = await ask_client(responses_config.create(), context)
    assert result.message == ModelMessage("ok")
    options = (
        {
            "temperature": 0.7,
            "top_p": 0.95,
            "service_tier": "auto",
            "truncation": "disabled",
            "reasoning": {"effort": "low", "summary": "auto"},
            "max_output_tokens": 150,
            "max_tool_calls": 3,
            "top_logprobs": 4,
            "metadata": {"task": "test"},
        }
        if configured
        else {}
    )
    # Strict compatible endpoints reject explicit nulls for unset generation options.
    assert responses_api.body == {
        "model": "gpt-5",
        "stream": False,
        "store": True,
        "parallel_tool_calls": not configured,
        "instructions": "You are a helpful assistant.\nBe brief.",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "go"}]}],
        **options,
    }
