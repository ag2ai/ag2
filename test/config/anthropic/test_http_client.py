# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import httpx2
import pytest
from dirty_equals import IsPartialDict

from ag2 import Context
from ag2.config.anthropic import AnthropicConfig
from ag2.events import ModelMessage, ModelMessageChunk, Usage
from test.config.anthropic._helpers import Events, MessagesAPI, send


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["json", "sse"])
async def test_messages_use_the_supplied_transport(context: Context, api: MessagesAPI, streaming: bool) -> None:
    chunks = Events[ModelMessageChunk]()
    context.stream.where(ModelMessageChunk).subscribe(chunks.record)
    async with httpx2.AsyncClient(
        transport=httpx2.MockTransport(api), timeout=httpx2.Timeout(33.0, connect=5.0)
    ) as http_client:
        config = AnthropicConfig(
            model="claude-haiku-4-5",
            api_key="test",
            streaming=streaming,
            http_client=http_client,
            base_url="https://anthropic.example.org",
            default_headers={"x-client": "ag2"},
        )
        reply = await send(config.create(), context)

    request = api.request
    assert request.method == "POST"
    assert str(request.url) == "https://anthropic.example.org/v1/messages"
    assert dict(request.headers) == IsPartialDict({"authorization": "Bearer test", "x-client": "ag2"})
    assert request.extensions == IsPartialDict({"timeout": {"connect": 5.0, "read": 33.0, "write": 33.0, "pool": 33.0}})
    assert api.body == IsPartialDict({
        "model": "claude-haiku-4-5",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}
        ],
    })
    assert reply.response_id == "msg_1"
    assert reply.model == "claude-haiku-4-5"
    assert reply.provider == "anthropic"
    assert reply.finish_reason == "end_turn"
    assert reply.message == ModelMessage("ok")
    assert reply.usage == Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2)
    assert chunks == ([ModelMessageChunk("ok")] if streaming else [])
