# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ag2 import Agent
from ag2.events import Usage

from ._helpers import config, message, response, streaming_config, text_delta


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("extended", [800, 0, None], ids=["mixed", "30m-only", "no-breakdown"])
async def test_cache_write_retention(streaming: bool, extended: int | None) -> None:
    details: dict[str, object] = {"cached_tokens": 30, "cache_write_tokens": 1000}
    if extended is not None:
        details["cache_write_tokens_details"] = {"ttl_12h_tokens": extended, "ttl_30m_tokens": 1000 - extended}
    payload = response(
        message("ok"),
        usage={
            "input_tokens": 1200,
            "output_tokens": 20,
            "total_tokens": 1220,
            "input_tokens_details": details,
            "output_tokens_details": {"reasoning_tokens": 5},
        },
    )
    model = (
        streaming_config([text_delta("ok"), {"type": "response.completed", "sequence_number": 2, "response": payload}])
        if streaming
        else config(payload)
    )
    reply = await Agent("assistant", config=model).ask("Summarize the corpus.")
    assert reply.body == "ok"
    usage = await reply.usage()
    assert usage.total == Usage(
        prompt_tokens=1200,
        completion_tokens=20,
        total_tokens=1220,
        cache_read_input_tokens=30,
        cache_creation_input_tokens=1000,
        cache_creation_extended_input_tokens=extended,
        thinking_tokens=5,
    )
