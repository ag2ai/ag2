# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Usage as an AG-UI client receives it after SDK parsing and report aggregation."""

import pytest
from anthropic.types import Message, TextBlock, Usage

pytest.importorskip("ag_ui")

from ag_ui.core import (
    RunFinishedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
    TokenUsage,
    UserMessage,
)

from ag2 import Agent
from ag2.ag_ui import AGUIStream
from ag2.config.anthropic import AnthropicConfig
from ag2.events import ModelMessage, ModelMessageChunk, ModelResponse, MultipartModelMessage
from ag2.testing import TestConfig, Turn
from test.ag_ui.harness import dispatch_events, dispatch_run, run_input
from test.config.anthropic._helpers import MessagesAPI


@pytest.mark.asyncio
@pytest.mark.parametrize("final", [None, "Final.", ""], ids=["no-pause", "pause", "textless-final"])
async def test_multipart_stream_reaches_ag_ui_once(final: str | None) -> None:
    parts = ["Part one. ", "Part two."]
    script: list[Turn] = [*(ModelMessageChunk(part) for part in parts), ModelMessage("".join(parts))]
    if final is None:
        script.append(ModelResponse(MultipartModelMessage(parts)))
    else:
        if final:
            script.append(ModelMessageChunk(final))
        script.extend([ModelMessage(final), ModelResponse(ModelMessage(final) if final else None)])
    agent = Agent("test_agent", config=TestConfig(*script))
    events = await dispatch_events(AGUIStream(agent), run_input(UserMessage(id="msg_1", content="go")))

    assert sum(isinstance(event, TextMessageStartEvent) for event in events) == 1 + bool(final)
    assert sum(isinstance(event, TextMessageEndEvent) for event in events) == 1 + bool(final)
    assert "".join(event.delta for event in events if isinstance(event, TextMessageContentEvent)) == (
        "Part one. Part two." + (final or "")
    )
    assert isinstance(events[-1], RunFinishedEvent)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "counts,expected",
    [
        pytest.param(
            {"input_tokens": 100, "output_tokens": 300, "output_tokens_details": {"thinking_tokens": 214}},
            TokenUsage(
                provider="anthropic",
                model="claude-haiku-4-5",
                input_tokens=100,
                output_tokens=300,
                total_tokens=400,
                reasoning_tokens=214,
            ),
            id="reasoning",
        ),
        pytest.param(
            {"input_tokens": 100, "output_tokens": 8},
            TokenUsage(
                provider="anthropic", model="claude-haiku-4-5", input_tokens=100, output_tokens=8, total_tokens=108
            ),
            id="unmeasured",
        ),
        pytest.param(
            {
                "cache_creation": {"ephemeral_1h_input_tokens": 0, "ephemeral_5m_input_tokens": 0},
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "inference_geo": "global",
                "input_tokens": 36,
                "output_tokens": 269,
                "output_tokens_details": {"thinking_tokens": 45},
                "server_tool_use": None,
                "service_tier": "standard",
            },
            TokenUsage(
                provider="anthropic",
                model="claude-haiku-4-5",
                input_tokens=36,
                output_tokens=269,
                total_tokens=305,
                reasoning_tokens=45,
                cached_input_tokens=0,
                cache_write_input_tokens=0,
            ),
            id="measured-zero",
        ),
        pytest.param(
            {"input_tokens": 10, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 5, "output_tokens": 20},
            TokenUsage(
                provider="anthropic",
                model="claude-haiku-4-5",
                input_tokens=115,
                output_tokens=20,
                total_tokens=135,
                cached_input_tokens=100,
                cache_write_input_tokens=5,
            ),
            id="cached-input",
        ),
    ],
)
async def test_run_finished_reports_anthropic_usage(
    api: MessagesAPI, config: AnthropicConfig, counts: dict[str, object], expected: TokenUsage
) -> None:
    api.replies.append(
        Message(
            id="msg_1",
            type="message",
            role="assistant",
            model=config.model,
            content=[TextBlock(type="text", text="done")],
            stop_reason="end_turn",
            usage=Usage.model_validate(counts),
        )
    )
    agent = Agent("test_agent", config=config)
    frames = await dispatch_run(AGUIStream(agent), run_input(UserMessage(id="msg_1", content="go")))
    finished = RunFinishedEvent.model_validate(frames[-1])
    assert finished.usage == [expected]
