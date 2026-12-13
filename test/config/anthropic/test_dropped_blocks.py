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
from fast_depends.use import SerializerCls

from ag2 import Context, MemoryStream
from ag2.config.anthropic.events import (
    AnthropicContainerUploadEvent,
    AnthropicRedactedThinkingEvent,
    AnthropicRedactedThinkingObservation,
    AnthropicServerToolCallEvent,
)
from ag2.config.anthropic.mappers import convert_messages
from ag2.policies import SlidingWindowPolicy
from test.config.anthropic._helpers import call_with_json_blocks

REDACTED = RedactedThinkingBlock(data="EroBCkYIBBgCKkA...", type="redacted_thinking")
UPLOAD = ContainerUploadBlock(file_id="file_011CQ7", type="container_upload")


@pytest.mark.asyncio
async def test_redacted_thinking_is_recorded() -> None:
    response, events = await call_with_json_blocks([REDACTED, TextBlock(text="ok", type="text")])

    assert AnthropicRedactedThinkingObservation(block=REDACTED) in events
    assert convert_messages([*events, response], SerializerCls) == [
        {
            "role": "assistant",
            "content": [{"type": "redacted_thinking", "data": REDACTED.data}, {"type": "text", "text": "ok"}],
        }
    ]


@pytest.mark.asyncio
async def test_trim_does_not_bind_a_later_legacy_call_to_an_interrupted_observation() -> None:
    block = ServerToolUseBlock(type="server_tool_use", id="srvtoolu_1", name="web_search", input={"query": "Paris"})
    call = AnthropicServerToolCallEvent.from_block(block)
    assert call is not None
    observation = AnthropicRedactedThinkingObservation(block=REDACTED)
    context = Context(stream=MemoryStream())

    _, trimmed = await SlidingWindowPolicy(max_events=1).apply([], [observation, call], context)

    assert trimmed == [call]


@pytest.mark.asyncio
async def test_container_upload_is_recorded() -> None:
    _, events = await call_with_json_blocks([UPLOAD, TextBlock(text="ok", type="text")])

    [event] = [e for e in events if isinstance(e, AnthropicContainerUploadEvent)]
    assert event.file_id == "file_011CQ7"


@pytest.mark.asyncio
async def test_unrecognized_block_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        await call_with_json_blocks([{"type": "something_anthropic_adds_next"}])

    assert "something_anthropic_adds_next" in caplog.text


def test_redacted_thinking_replays_verbatim() -> None:
    result = convert_messages([AnthropicRedactedThinkingEvent(block=REDACTED)], SerializerCls)

    assert result == [{"role": "assistant", "content": [{"data": "EroBCkYIBBgCKkA...", "type": "redacted_thinking"}]}]


def test_container_upload_is_never_replayed() -> None:
    # The API refuses it inside an assistant turn; replaying would 400 the next request.
    assert convert_messages([AnthropicContainerUploadEvent(block=UPLOAD)], SerializerCls) == []
