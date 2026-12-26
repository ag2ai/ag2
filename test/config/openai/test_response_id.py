# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import httpx2
import pytest
from dirty_equals import IsPartialDict

from ag2 import Agent, MemoryStream
from ag2.config import OpenAICompletionsConfig, OpenAIResponsesConfig
from ag2.events import ModelMessage, ModelMessageChunk, ModelResponse, Usage
from test.config._helpers import recording

from ._helpers import (
    MockAPI,
    completion,
    completion_chunk,
    completion_sse,
    message,
    response,
    sse,
    text_delta,
)


async def _check_reply_and_history(
    config: OpenAICompletionsConfig | OpenAIResponsesConfig, *, model: str, finish_reason: str, response_id: str
) -> None:
    stream = MemoryStream()
    events = recording(stream)
    reply = await Agent("test", config=config).ask("go", stream=stream)

    assert reply.body == "ok"
    [saved] = [e for e in await stream.history.get_events() if isinstance(e, ModelResponse)]
    for turn in (reply.response, saved):
        # ModelResponse equality excludes tracing fields.
        assert (turn.model, turn.provider, turn.finish_reason, turn.response_id) == (
            model,
            "openai",
            finish_reason,
            response_id,
        )
        assert turn == ModelResponse(
            ModelMessage("ok"),
            usage=Usage(
                prompt_tokens=8,
                completion_tokens=3,
                total_tokens=11,
                cache_read_input_tokens=2,
                cache_creation_input_tokens=4,
                thinking_tokens=1,
            ),
        )
    assert [e for e in events if isinstance(e, ModelMessageChunk)] == (
        [ModelMessageChunk("o"), ModelMessageChunk("k")] if config.streaming else []
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
class TestResponseMetadataAndUsage:
    async def test_chat_completions(self, streaming: bool) -> None:
        usage = {
            "prompt_tokens": 8,
            "completion_tokens": 3,
            "total_tokens": 11,
            "prompt_tokens_details": {"cached_tokens": 2, "cache_write_tokens": 4},
            "completion_tokens_details": {"reasoning_tokens": 1},
        }
        if streaming:
            reply = completion_sse([
                completion_chunk({"content": "o"}),
                completion_chunk({"content": "k"}, "stop"),
                {**completion_chunk({}), "choices": [], "usage": usage, "model": ""},
            ])
        else:
            reply = httpx2.Response(200, json=completion(usage=usage))

        api = MockAPI(reply)
        async with api.client() as http:
            config = OpenAICompletionsConfig(model="requested", api_key="test", streaming=streaming, http_client=http)
            await _check_reply_and_history(config, model="test-model", finish_reason="stop", response_id="chatcmpl_1")

        assert api.body == IsPartialDict({"model": "requested", "stream": streaming})
        if streaming:
            assert api.body == IsPartialDict({"stream_options": {"include_usage": True}})
        else:
            assert "stream_options" not in api.body

    async def test_responses(self, streaming: bool) -> None:
        payload = response(
            message("ok"),
            usage={
                "input_tokens": 8,
                "output_tokens": 3,
                "total_tokens": 11,
                "input_tokens_details": {"cached_tokens": 2, "cache_write_tokens": 4},
                "output_tokens_details": {"reasoning_tokens": 1},
            },
        )
        if streaming:
            reply = sse([
                text_delta("o"),
                text_delta("k", 2),
                {"type": "response.output_item.done", "sequence_number": 3, "output_index": 0, "item": message("ok")},
                {"type": "response.completed", "sequence_number": 4, "response": payload},
            ])
        else:
            reply = httpx2.Response(200, json=payload)

        api = MockAPI(reply)
        async with api.client() as http:
            config = OpenAIResponsesConfig(model="requested", api_key="test", streaming=streaming, http_client=http)
            await _check_reply_and_history(config, model="gpt-5", finish_reason="completed", response_id="resp_1")

        assert api.body == IsPartialDict({"model": "requested", "stream": streaming})
        assert "stream_options" not in api.body
