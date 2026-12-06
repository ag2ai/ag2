# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from uuid import UUID

import pytest

pytest.importorskip("anthropic")
pytest.importorskip("google.genai")
pytest.importorskip("openai")

from anthropic.types import ServerToolUseBlock
from google.genai.types import Blob, Part
from openai.types.responses import ResponseReasoningItem

from ag2.config.anthropic.events import AnthropicServerToolCallEvent
from ag2.config.gemini.events import GeminiServerToolCallEvent
from ag2.config.openai.events import OpenAIReasoningEvent
from ag2.events import UnknownEvent
from ag2.streams.redis import RedisStorage, Serializer

pytestmark = [pytest.mark.redis, pytest.mark.asyncio]


async def test_gemini_server_tool_call_event(
    redis_storage: RedisStorage, serializer: Serializer, stream_id: UUID
) -> None:
    event = GeminiServerToolCallEvent(
        id="grounding-1",
        name="grounding",
        arguments='{"queries": ["ag2"]}',
        part=Part(text="search results for ag2", inline_data=Blob(data=b"\xff\xd8\xff", mime_type="image/jpeg")),
    )
    await redis_storage.set_history(stream_id, [event])
    [restored] = await redis_storage.get_history(stream_id)
    if serializer is Serializer.JSON:
        assert isinstance(restored, UnknownEvent)
        assert restored.type_name == "ag2.config.gemini.events.GeminiServerToolCallEvent"
        assert restored.data == event.to_dict()
        assert restored.data["part"]["data"]["text"] == "search results for ag2"
        restored = GeminiServerToolCallEvent.from_dict(restored.data)
    assert isinstance(restored, GeminiServerToolCallEvent)
    assert isinstance(restored.part, Part)
    assert restored.part == event.part


async def test_anthropic_server_tool_call_event(
    redis_storage: RedisStorage, serializer: Serializer, stream_id: UUID
) -> None:
    block = ServerToolUseBlock(id="srvtoolu_1", name="web_search", input={"query": "ag2"}, type="server_tool_use")
    event = AnthropicServerToolCallEvent.from_block(block)
    assert event is not None
    await redis_storage.set_history(stream_id, [event])
    [restored] = await redis_storage.get_history(stream_id)
    if serializer is Serializer.JSON:
        assert isinstance(restored, UnknownEvent)
        assert restored.type_name == "ag2.config.anthropic.events.AnthropicServerToolCallEvent"
        assert restored.data == event.to_dict()
        assert restored.data["block"]["data"]["input"] == {"query": "ag2"}
        restored = AnthropicServerToolCallEvent.from_dict(restored.data)
    assert isinstance(restored, AnthropicServerToolCallEvent)
    assert isinstance(restored.block, ServerToolUseBlock)
    assert restored.block == block


async def test_openai_reasoning_event(redis_storage: RedisStorage, serializer: Serializer, stream_id: UUID) -> None:
    item = ResponseReasoningItem(id="rs_1", type="reasoning", summary=[])
    event = OpenAIReasoningEvent("thinking...", item=item)
    await redis_storage.set_history(stream_id, [event])
    [restored] = await redis_storage.get_history(stream_id)
    if serializer is Serializer.JSON:
        assert isinstance(restored, UnknownEvent)
        assert restored.type_name == "ag2.config.openai.events.OpenAIReasoningEvent"
        assert restored.data == event.to_dict()
        assert restored.data["item"]["data"]["id"] == "rs_1"
        restored = OpenAIReasoningEvent.from_dict(restored.data)
    assert isinstance(restored, OpenAIReasoningEvent)
    assert isinstance(restored.item, ResponseReasoningItem)
    assert restored.item == item
