# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from google.genai import types
from google.genai.types import GenerateContentResponseUsageMetadata as Metadata

pytest.importorskip("ag_ui")

from ag_ui.core import RunFinishedEvent, TokenUsage, UserMessage

from ag2 import Agent
from ag2.ag_ui import AGUIStream
from test.ag_ui.harness import dispatch_run, run_input

from ._helpers import GeminiAPI, candidate


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        pytest.param(
            Metadata(prompt_token_count=12, candidates_token_count=10, thoughts_token_count=30, total_token_count=52),
            TokenUsage(
                provider="google",
                model="gemini-3.6-flash",
                input_tokens=12,
                output_tokens=40,
                total_tokens=52,
                reasoning_tokens=30,
            ),
            id="thoughts-included-once",
        ),
        pytest.param(
            Metadata(
                prompt_token_count=1200,
                cached_content_token_count=1000,
                candidates_token_count=10,
                total_token_count=1210,
            ),
            TokenUsage(
                provider="google",
                model="gemini-3.6-flash",
                input_tokens=1200,
                output_tokens=10,
                total_tokens=1210,
                cached_input_tokens=1000,
            ),
            id="cached-already-in-input",
        ),
    ],
)
async def test_ag_ui_reports_gemini_usage(api: GeminiAPI, metadata: Metadata, expected: TokenUsage) -> None:
    response = candidate(types.Part(text="done"))
    response.usage_metadata = metadata
    api.reply(response)
    agent = Agent("test_agent", config=api.config)

    frames = await dispatch_run(AGUIStream(agent), run_input(UserMessage(id="msg_1", content="go")))

    finished = RunFinishedEvent.model_validate(frames[-1])
    assert finished.usage == [expected]
