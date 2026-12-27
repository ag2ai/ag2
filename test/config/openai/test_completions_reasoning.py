# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import httpx2
import pytest

from ag2 import Context
from ag2.events import ModelMessage, ModelMessageChunk, ModelReasoning
from test.config._helpers import recording

from ._helpers import MockAPI, ask_client, chat_config, completion, completion_chunk, completion_sse


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"reasoning_content": "thought"}, "thought"),
        ({"reasoning": "thought"}, "thought"),
        ({"reasoning_content": "preferred", "reasoning": "fallback"}, "preferred"),
        ({"reasoning_content": "", "reasoning": "fallback"}, "fallback"),
        ({"reasoning_content": None, "reasoning": "fallback"}, "fallback"),
    ],
)
async def test_reasoning_field_precedence(
    context: Context, fields: dict[str, str | None], expected: str, streaming: bool
) -> None:
    if streaming:
        api = MockAPI(completion_sse([completion_chunk(fields), completion_chunk({"content": "ok"}, "stop")]))
    else:
        msg = {"role": "assistant", "content": "ok", **fields}
        api = MockAPI(
            httpx2.Response(200, json=completion(choices=[{"index": 0, "message": msg, "finish_reason": "stop"}]))
        )
    events = recording(context.stream)
    result = await ask_client(chat_config(api, streaming=streaming).create(), context)
    assert result.message == ModelMessage("ok")
    chunks = [ModelMessageChunk("ok")] if streaming else []
    assert events == [ModelReasoning(expected), *chunks, ModelMessage("ok")]


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
async def test_stream_emits_reasoning_per_delta(context: Context, field: str) -> None:
    api = MockAPI(
        completion_sse([
            completion_chunk({field: "step 1 "}),
            completion_chunk({field: "step 2"}),
            completion_chunk({"content": "ok"}, "stop"),
        ])
    )
    events = recording(context.stream)
    result = await ask_client(chat_config(api, streaming=True).create(), context)
    assert result.message == ModelMessage("ok")
    assert events == [ModelReasoning("step 1 "), ModelReasoning("step 2"), ModelMessageChunk("ok"), ModelMessage("ok")]
