# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Block types the response loop used to drop without a trace.

The loop had no ``else``, so an unrecognized block produced no event, no warning
and no history entry. Two stable ``ContentBlock`` arms fell through it.

Replay behaviour was measured against the live API:

- ``redacted_thinking`` is permitted in an assistant turn (a bogus ``data`` is
  rejected as ``Invalid `data` in `redacted_thinking` block``, i.e. the shape is
  accepted) and Anthropic's own docs require it echoed back unchanged.
- ``container_upload`` is refused: ``'container_upload' blocks are not permitted
  within assistant turns``. It must be recorded but never replayed.
"""

import pytest
from anthropic.types import ContainerUploadBlock, RedactedThinkingBlock, ServerToolUseBlock, TextBlock
from fast_depends.pydantic import PydanticSerializer

from ag2 import Context
from ag2.config.anthropic.events import (
    AnthropicContainerUploadEvent,
    AnthropicRedactedThinkingEvent,
    AnthropicRedactedThinkingObservation,
    AnthropicServerToolCallEvent,
)
from ag2.config.anthropic.mappers import convert_messages
from ag2.policies import SlidingWindowPolicy
from test.config.anthropic._helpers import call_with_json_blocks


@pytest.fixture
def redacted() -> RedactedThinkingBlock:
    return RedactedThinkingBlock(data="EroBCkYIBBgCKkA...", type="redacted_thinking")


@pytest.fixture
def upload() -> ContainerUploadBlock:
    return ContainerUploadBlock(file_id="file_011CQ7", type="container_upload")


@pytest.mark.asyncio
async def test_redacted_thinking_is_recorded(context: Context, redacted: RedactedThinkingBlock) -> None:
    response, events = await call_with_json_blocks(context, [redacted, TextBlock(text="ok", type="text")])

    assert AnthropicRedactedThinkingObservation(block=redacted) in events
    assert convert_messages([*events, response], PydanticSerializer()) == [
        {
            "role": "assistant",
            "content": [{"type": "redacted_thinking", "data": redacted.data}, {"type": "text", "text": "ok"}],
        }
    ]


@pytest.mark.asyncio
async def test_trim_does_not_bind_a_later_legacy_call_to_an_interrupted_observation(
    context: Context, redacted: RedactedThinkingBlock
) -> None:
    block = ServerToolUseBlock(type="server_tool_use", id="srvtoolu_1", name="web_search", input={"query": "Paris"})
    call = AnthropicServerToolCallEvent.from_block(block)
    assert call is not None
    observation = AnthropicRedactedThinkingObservation(block=redacted)

    _, trimmed = await SlidingWindowPolicy(max_events=1).apply([], [observation, call], context)

    assert trimmed == [call]


@pytest.mark.asyncio
async def test_container_upload_is_recorded(context: Context, upload: ContainerUploadBlock) -> None:
    response, events = await call_with_json_blocks(context, [upload, TextBlock(text="ok", type="text")])

    [event] = [e for e in events if isinstance(e, AnthropicContainerUploadEvent)]
    assert event.file_id == "file_011CQ7"
    assert convert_messages([*events, response], PydanticSerializer()) == [
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}
    ]


@pytest.mark.asyncio
async def test_unrecognized_block_is_logged(context: Context, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        await call_with_json_blocks(context, [{"type": "something_anthropic_adds_next"}])

    assert "something_anthropic_adds_next" in caplog.text


def test_redacted_thinking_replays_verbatim(redacted: RedactedThinkingBlock) -> None:
    result = convert_messages([AnthropicRedactedThinkingEvent(block=redacted)], PydanticSerializer())

    assert result == [{"role": "assistant", "content": [{"data": "EroBCkYIBBgCKkA...", "type": "redacted_thinking"}]}]


def test_container_upload_is_never_replayed(upload: ContainerUploadBlock) -> None:
    # The API refuses it inside an assistant turn; replaying would 400 the next request.
    assert convert_messages([AnthropicContainerUploadEvent(block=upload)], PydanticSerializer()) == []
