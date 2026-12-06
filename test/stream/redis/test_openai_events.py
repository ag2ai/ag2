# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from uuid import UUID

import pytest

pytest.importorskip("openai")

from openai.types.responses import ResponseReasoningItem

from ag2.config.openai.events import OpenAIReasoningEvent
from ag2.events import UnknownEvent
from ag2.streams.redis import RedisStorage, Serializer

pytestmark = [pytest.mark.redis, pytest.mark.asyncio]


async def test_openai_reasoning_event(redis_storage: RedisStorage, serializer: Serializer, stream_id: UUID) -> None:
    item = ResponseReasoningItem(id="rs_1", type="reasoning", summary=[])
    event = OpenAIReasoningEvent("thinking...", item=item)
    await redis_storage.set_history(stream_id, [event])
    [restored] = await redis_storage.get_history(stream_id)
    if serializer is Serializer.JSON:
        assert restored == UnknownEvent(type_name="ag2.config.openai.events.OpenAIReasoningEvent", data=event.to_dict())
        assert isinstance(restored, UnknownEvent)
        restored = OpenAIReasoningEvent.from_dict(restored.data)
    assert isinstance(restored, OpenAIReasoningEvent)
    assert restored.item == item
