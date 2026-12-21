# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""A stream that ends in something other than `response.completed` is still reported.

`response.incomplete` returns its truncated output and metadata without executing
tools. Failed responses and stream `error` events raise `openai.APIError` rather
than making a failed model call look like a successful agent reply.
"""

from typing import Any

import pytest
from openai import APIError

from ag2 import Agent, MemoryStream
from ag2.events import UsageEvent
from ag2.tools import tool

from ._helpers import USAGE, ask, config, message, response, streaming_config


@pytest.mark.asyncio
async def test_incomplete_event_keeps_response_metadata_and_truncated_text() -> None:
    truncated = response(message("partial"), status="incomplete", incomplete_details={"reason": "max_output_tokens"})
    events = [
        {"type": "response.output_text.delta", "sequence_number": 1, "item_id": "msg_1", "output_index": 0,
         "content_index": 0, "delta": "partial", "logprobs": []},
        {"type": "response.incomplete", "sequence_number": 2, "response": truncated},
    ]  # fmt: skip

    result = await ask(streaming_config(events), stream=MemoryStream())

    assert result.finish_reason == "incomplete"
    assert result.response_id == "resp_1"
    assert result.model == "gpt-5"
    assert result.usage.prompt_tokens == USAGE["input_tokens"]
    assert result.usage.completion_tokens == USAGE["output_tokens"]
    assert result.message is not None
    assert result.message.content == "partial"
    assert result.response_force


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event", "expected_message"),
    [
        pytest.param(
            {
                "type": "response.failed",
                "sequence_number": 1,
                "response": response(status="failed", error={"code": "server_error", "message": "boom"}),
            },
            "boom",
            id="failed",
        ),
        pytest.param(
            {"type": "error", "sequence_number": 1, "code": "server_error", "message": "boom", "param": None},
            "boom",
            id="error",
        ),
    ],
)
async def test_failure_event_raises(event: dict[str, Any], expected_message: str) -> None:
    stream = MemoryStream()
    with pytest.raises(APIError, match=expected_message) as exc_info:
        await ask(streaming_config([event]), stream=stream)

    assert exc_info.value.code == "server_error"
    if event["type"] == "response.failed":
        assert [e.usage.prompt_tokens for e in await stream.history.get_events() if isinstance(e, UsageEvent)] == [
            USAGE["input_tokens"]
        ]


@pytest.mark.asyncio
async def test_non_streaming_failed_response_raises_and_records_usage() -> None:
    stream = MemoryStream()
    failed = response(status="failed", error={"code": "server_error", "message": "boom"})

    with pytest.raises(APIError, match="boom") as exc_info:
        await ask(config(failed), stream=stream)

    assert exc_info.value.code == "server_error"
    assert [e.usage.prompt_tokens for e in await stream.history.get_events() if isinstance(e, UsageEvent)] == [
        USAGE["input_tokens"]
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_failed_response_does_not_become_an_agent_reply(streaming: bool) -> None:
    failed = response(status="failed", error={"code": "server_error", "message": "boom"})
    events = [{"type": "response.failed", "sequence_number": 1, "response": failed}]
    model_config = streaming_config(events) if streaming else config(failed)

    with pytest.raises(APIError, match="boom"):
        await Agent("agent", config=model_config).ask("go")


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_incomplete_response_does_not_execute_tools(streaming: bool) -> None:
    @tool(description="Record execution")
    def record(value: str) -> str:
        raise AssertionError("An incomplete response must not execute tools")

    call = {
        "id": "call_1",
        "type": "function_call",
        "call_id": "call_1",
        "name": "record",
        "arguments": '{"value":"hi"}',
        "status": "completed",
    }
    incomplete = response(
        message("partial"), call, status="incomplete", incomplete_details={"reason": "max_output_tokens"}
    )
    events = [
        {
            "type": "response.output_text.delta",
            "sequence_number": 1,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "partial",
            "logprobs": [],
        },
        {"type": "response.output_item.done", "sequence_number": 2, "output_index": 1, "item": call},
        {"type": "response.incomplete", "sequence_number": 3, "response": incomplete},
    ]
    model_config = streaming_config(events) if streaming else config(incomplete)

    reply = await Agent("agent", config=model_config, tools=[record]).ask("go")

    assert reply.response.finish_reason == "incomplete"
    assert reply.body == "partial"
