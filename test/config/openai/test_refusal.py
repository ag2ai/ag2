# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""OpenAI sends a refusal instead of output text, not an empty reply."""

import httpx2
import pytest
from dirty_equals import IsPartialDict
from pydantic import BaseModel, ValidationError

from ag2 import Agent, Context
from ag2.config import ModelConfig

from ._helpers import (
    MockAPI,
    ask_client,
    chat_config,
    completion,
    completion_chunk,
    completion_sse,
    config,
    response,
    streaming_config,
)


class Weather(BaseModel):
    temperature: float


@pytest.fixture
def refusal() -> str:
    return "I'm sorry, I can't help with that."


@pytest.fixture
def refusal_config(api: str, streaming: bool, refusal: str) -> ModelConfig:
    first, second = refusal[:8], refusal[8:]
    if api == "responses":
        payload = response({
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "refusal", "refusal": refusal}],
        })
        if not streaming:
            return config(payload)

        ids = {"item_id": "msg_1", "output_index": 0, "content_index": 0}
        return streaming_config([
            {"type": "response.refusal.delta", "sequence_number": 1, **ids, "delta": first},
            {"type": "response.refusal.delta", "sequence_number": 2, **ids, "delta": second},
            {"type": "response.refusal.done", "sequence_number": 3, **ids, "refusal": refusal},
            {"type": "response.completed", "sequence_number": 4, "response": payload},
        ])

    if streaming:
        reply = completion_sse([
            completion_chunk({"role": "assistant", "refusal": ""}),
            completion_chunk({"refusal": first}),
            completion_chunk({"refusal": second}),
            completion_chunk({}, "stop"),
        ])
    else:
        message = {"role": "assistant", "content": None, "refusal": refusal}
        choice = {"index": 0, "finish_reason": "stop", "message": message}
        reply = httpx2.Response(200, json=completion(choices=[choice]))
    return chat_config(MockAPI(reply), streaming=streaming)


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["responses", "completions"])
@pytest.mark.parametrize("streaming", [False, True])
class TestRefusal:
    async def test_refusal_is_the_reply(self, context: Context, refusal_config: ModelConfig, refusal: str) -> None:
        result = await ask_client(refusal_config.create(), context)

        assert result.content == refusal

    async def test_schema_validation_reports_refusal(self, refusal_config: ModelConfig, refusal: str) -> None:
        agent = Agent("weather", config=refusal_config)
        reply = await agent.ask("What's the weather?", response_schema=Weather)

        assert reply.body == refusal
        with pytest.raises(ValidationError) as exc:
            await reply.content()
        assert exc.value.errors() == [IsPartialDict({"input": refusal})]
