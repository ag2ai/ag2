# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from uuid import UUID

import pytest

pytest.importorskip("google.genai")

from google.genai.types import Blob, Part

from ag2.config.gemini.events import GeminiServerToolCallEvent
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
        assert restored == UnknownEvent(
            type_name="ag2.config.gemini.events.GeminiServerToolCallEvent", data=event.to_dict()
        )
        assert isinstance(restored, UnknownEvent)
        restored = GeminiServerToolCallEvent.from_dict(restored.data)
    assert isinstance(restored, GeminiServerToolCallEvent)
    assert restored.part == event.part
