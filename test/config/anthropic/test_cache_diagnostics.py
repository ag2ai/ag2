# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from anthropic.types import CacheMissSystemChanged, CacheMissUnavailable, Diagnostics, Message, TextBlock, Usage
from dirty_equals import IsPartialDict

from ag2 import Context
from ag2.config.anthropic import AnthropicConfig
from ag2.config.anthropic.events import AnthropicCacheDiagnostics
from test.config.anthropic._helpers import Events, MessagesAPI, send


def _message(message_id: str, diagnostics: Diagnostics | None) -> Message:
    return Message(
        id=message_id,
        type="message",
        role="assistant",
        model="claude-haiku-4-5",
        content=[TextBlock(type="text", text="ok")],
        stop_reason="end_turn",
        usage=Usage(input_tokens=2, output_tokens=1),
        diagnostics=diagnostics,
    )


@pytest.mark.asyncio
async def test_diagnostics_follow_the_last_message_id_and_only_report_misses(
    context: Context, config: AnthropicConfig, api: MessagesAPI
) -> None:
    api.replies.extend([
        _message("msg_1", None),
        _message(
            "msg_2",
            Diagnostics(cache_miss_reason=CacheMissSystemChanged(type="system_changed", cache_missed_input_tokens=37)),
        ),
        _message("msg_3", Diagnostics(cache_miss_reason=CacheMissUnavailable(type="unavailable"))),
    ])
    client = config.copy(cache_diagnostics=True).create()
    reports = Events[AnthropicCacheDiagnostics]()
    context.stream.where(AnthropicCacheDiagnostics).subscribe(reports.record)
    for prompt in ["First", "Changed", "Changed"]:
        context.prompt[:] = [prompt]
        await send(client, context)

    assert [json.loads(request.content) for request in api.requests] == [
        IsPartialDict({"diagnostics": {"previous_message_id": previous}}) for previous in [None, "msg_1", "msg_2"]
    ]
    assert reports == [
        AnthropicCacheDiagnostics("system_changed", cache_missed_input_tokens=37, previous_message_id="msg_1"),
        AnthropicCacheDiagnostics("unavailable", previous_message_id="msg_2"),
    ]
