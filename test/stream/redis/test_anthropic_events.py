# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from uuid import UUID

import pytest

pytest.importorskip("anthropic")

from anthropic.types import ServerToolUseBlock

from ag2.config.anthropic.events import AnthropicServerToolCallEvent
from ag2.events import UnknownEvent
from ag2.streams.redis import RedisStorage, Serializer

pytestmark = [pytest.mark.redis, pytest.mark.asyncio]


async def test_anthropic_server_tool_call_event(
    redis_storage: RedisStorage, serializer: Serializer, stream_id: UUID
) -> None:
    block = ServerToolUseBlock(id="srvtoolu_1", name="web_search", input={"query": "ag2"}, type="server_tool_use")
    event = AnthropicServerToolCallEvent.from_block(block)
    assert event is not None
    await redis_storage.set_history(stream_id, [event])
    [restored] = await redis_storage.get_history(stream_id)
    if serializer is Serializer.JSON:
        assert restored == UnknownEvent(
            type_name="ag2.config.anthropic.events.AnthropicServerToolCallEvent", data=event.to_dict()
        )
        assert isinstance(restored, UnknownEvent)
        restored = AnthropicServerToolCallEvent.from_dict(restored.data)
    assert isinstance(restored, AnthropicServerToolCallEvent)
    assert restored.block == block
