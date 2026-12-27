# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""A Structured Outputs refusal is the model's reply.

OpenAI answers a refused request with refusal text instead of output text: a `refusal`
content part (`response.refusal.delta` when streaming) in the Responses API, and
`message.refusal` with `content: null` (`delta.refusal`) in Chat Completions. Dropping
it leaves a reply with no body, which a response schema reads as no answer at all.
"""

from collections.abc import Mapping

import httpx2
import pytest

from ag2 import Context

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

REFUSAL = "I'm sorry, I can't help with that."

REFUSAL_MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "refusal", "refusal": REFUSAL}],
}


def refusal_events() -> list[Mapping[str, object]]:
    ids = {"item_id": "msg_1", "output_index": 0, "content_index": 0}
    return [
        {"type": "response.refusal.delta", "sequence_number": 1, **ids, "delta": REFUSAL[:8]},
        {"type": "response.refusal.delta", "sequence_number": 2, **ids, "delta": REFUSAL[8:]},
        {"type": "response.refusal.done", "sequence_number": 3, **ids, "refusal": REFUSAL},
        {"type": "response.completed", "sequence_number": 4, "response": response(REFUSAL_MESSAGE)},
    ]


def completions_reply(streaming: bool) -> httpx2.Response:
    if streaming:
        return completion_sse([
            completion_chunk({"role": "assistant", "refusal": ""}),
            completion_chunk({"refusal": REFUSAL[:8]}),
            completion_chunk({"refusal": REFUSAL[8:]}),
            completion_chunk({}, "stop"),
        ])
    message = {"role": "assistant", "content": None, "refusal": REFUSAL}
    return httpx2.Response(200, json=completion(choices=[{"index": 0, "finish_reason": "stop", "message": message}]))


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_responses_refusal_is_the_reply(context: Context, streaming: bool) -> None:
    model_config = streaming_config(refusal_events()) if streaming else config(response(REFUSAL_MESSAGE))

    result = await ask_client(model_config.create(), context)

    assert result.content == REFUSAL


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_completions_refusal_is_the_reply(context: Context, streaming: bool) -> None:
    model_config = chat_config(MockAPI(completions_reply(streaming)), streaming=streaming)

    result = await ask_client(model_config.create(), context)

    assert result.content == REFUSAL
