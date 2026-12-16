# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""OpenAI Responses API can return multiple ``output_text`` parts inside one
``ResponseOutputMessage`` or across multiple ``ResponseOutputMessage`` items
interleaved with server-side or function tool calls. All non-empty text parts
must be preserved in ``ModelResponse.message`` (as ``MultipartModelMessage``
when more than one part is present) and emitted once as a completed
``ModelMessage`` on the stream.
"""

from typing import Any

import pytest
from fast_depends.pydantic import PydanticSerializer

from ag2 import Agent, MemoryStream
from ag2.config.openai.mappers import convert_messages, events_to_responses_input
from ag2.events import (
    ModelMessage,
    ModelMessageChunk,
    ModelRequest,
    ModelResponse,
    MultipartModelMessage,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
)
from ag2.testing import TestConfig
from test.config.openai._helpers import (
    MCP_CALL,
    ask,
    config,
    message,
    recording,
    response,
    streaming_config,
)


def _multipart_message(*texts: str, item_id: str = "msg_1") -> dict[str, Any]:
    return {
        "id": item_id,
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []} for text in texts],
    }


def _text_delta(
    delta: str,
    *,
    item_id: str = "msg_1",
    output_index: int = 0,
    content_index: int = 0,
    sequence_number: int = 0,
) -> dict[str, Any]:
    return {
        "type": "response.output_text.delta",
        "item_id": item_id,
        "output_index": output_index,
        "content_index": content_index,
        "delta": delta,
        "logprobs": [],
        "sequence_number": sequence_number,
    }


@pytest.mark.asyncio
async def test_non_streaming_single_text_part() -> None:
    stream = MemoryStream()
    captured = recording(stream)

    result = await ask(config(response(message("Reykjavík."))), stream=stream)

    assert result.message == ModelMessage("Reykjavík.")
    assert result.content == "Reykjavík."
    assert [e for e in captured if isinstance(e, ModelMessage)] == [ModelMessage("Reykjavík.")]


@pytest.mark.asyncio
async def test_non_streaming_multiple_parts_in_one_message_are_preserved() -> None:
    stream = MemoryStream()
    captured = recording(stream)
    payload = response(_multipart_message("The capital of Iceland is Reykjavík.", "", " It sits on Faxa Bay."))

    result = await ask(config(payload), stream=stream)

    expected = "The capital of Iceland is Reykjavík. It sits on Faxa Bay."
    assert result.message == MultipartModelMessage(["The capital of Iceland is Reykjavík.", " It sits on Faxa Bay."])
    assert result.content == expected
    assert [e for e in captured if isinstance(e, ModelMessage)] == [ModelMessage(expected)]

    reply = await Agent("openai", config=TestConfig(result)).ask("hello")
    assert reply.body == expected


@pytest.mark.asyncio
async def test_non_streaming_multiple_output_messages_interleaved_with_tool_items() -> None:
    stream = MemoryStream()
    captured = recording(stream)
    payload = response(
        _multipart_message("Searching docs...", item_id="msg_1"),
        MCP_CALL,
        _multipart_message(" AG2 is an agent framework.", item_id="msg_2"),
    )

    result = await ask(config(payload), stream=stream)

    expected = "Searching docs... AG2 is an agent framework."
    assert result.message == MultipartModelMessage(["Searching docs...", " AG2 is an agent framework."])
    assert result.content == expected
    assert [e for e in captured if isinstance(e, ModelMessage)] == [ModelMessage(expected)]


@pytest.mark.asyncio
async def test_non_streaming_empty_text_parts_produce_no_message() -> None:
    stream = MemoryStream()
    captured = recording(stream)
    payload = response(_multipart_message("", ""))

    result = await ask(config(payload), stream=stream)

    assert result.message is None
    assert result.content is None
    assert [e for e in captured if isinstance(e, ModelMessage)] == []


@pytest.mark.asyncio
async def test_streaming_single_part_produces_model_message() -> None:
    stream = MemoryStream()
    captured = recording(stream)
    final_payload = response(message("Hello world."))
    sse_events = [
        {"type": "response.created", "sequence_number": 0, "response": final_payload},
        _text_delta("Hello ", sequence_number=1),
        _text_delta("world.", sequence_number=2),
        {"type": "response.completed", "sequence_number": 3, "response": final_payload},
    ]

    result = await ask(streaming_config(sse_events), stream=stream)

    assert result.message == ModelMessage("Hello world.")
    assert [e for e in captured if isinstance(e, ModelMessageChunk)] == [
        ModelMessageChunk("Hello "),
        ModelMessageChunk("world."),
    ]
    assert [e for e in captured if isinstance(e, ModelMessage)] == [ModelMessage("Hello world.")]


@pytest.mark.asyncio
async def test_streaming_preserves_parts_across_content_indices_and_items() -> None:
    stream = MemoryStream()
    captured = recording(stream)
    final_payload = response(
        _multipart_message("Part A.", " Part B.", item_id="msg_1"),
        _multipart_message(" Part C.", item_id="msg_2"),
    )
    sse_events = [
        {"type": "response.created", "sequence_number": 0, "response": final_payload},
        _text_delta("Part ", item_id="msg_1", output_index=0, content_index=0, sequence_number=1),
        _text_delta("A.", item_id="msg_1", output_index=0, content_index=0, sequence_number=2),
        _text_delta("", item_id="msg_1", output_index=0, content_index=1, sequence_number=3),
        _text_delta(" Part B.", item_id="msg_1", output_index=0, content_index=2, sequence_number=4),
        _text_delta(" Part C.", item_id="msg_2", output_index=1, content_index=0, sequence_number=5),
        {"type": "response.completed", "sequence_number": 6, "response": final_payload},
    ]

    result = await ask(streaming_config(sse_events), stream=stream)

    assert result.message == MultipartModelMessage(["Part A.", " Part B.", " Part C."])
    assert result.content == "Part A. Part B. Part C."
    assert [e for e in captured if isinstance(e, ModelMessage)] == [ModelMessage("Part A. Part B. Part C.")]


@pytest.mark.asyncio
async def test_streaming_incomplete_retains_received_multipart_text() -> None:
    stream = MemoryStream()
    captured = recording(stream)
    incomplete_payload = response(_multipart_message("First.", " Cut off"), status="incomplete")
    sse_events = [
        {"type": "response.created", "sequence_number": 0, "response": incomplete_payload},
        _text_delta("First.", item_id="msg_1", output_index=0, content_index=0, sequence_number=1),
        _text_delta(" Cut off", item_id="msg_2", output_index=1, content_index=0, sequence_number=2),
        {"type": "response.incomplete", "sequence_number": 3, "response": incomplete_payload},
    ]

    result = await ask(streaming_config(sse_events), stream=stream)

    assert result.message == MultipartModelMessage(["First.", " Cut off"])
    assert result.content == "First. Cut off"
    assert result.finish_reason == "incomplete"
    assert result.response_force is True
    assert [e for e in captured if isinstance(e, ModelMessage)] == [ModelMessage("First. Cut off")]


def test_events_to_responses_input_replays_multipart_message() -> None:
    history = [
        ModelRequest([TextInput("Explain")]),
        ModelResponse(
            MultipartModelMessage(["First part. ", "Second part."]),
            tool_calls=ToolCallsEvent([ToolCallEvent(id="call_1", name="lookup", arguments='{"q": "x"}')]),
        ),
    ]

    assert events_to_responses_input(history, PydanticSerializer()) == [
        {"role": "user", "content": [{"type": "input_text", "text": "Explain"}]},
        {"role": "assistant", "content": "First part. Second part."},
        {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": '{"q": "x"}'},
    ]


def test_events_to_responses_input_skips_empty_multipart_message() -> None:
    history = [
        ModelRequest([TextInput("Explain")]),
        ModelResponse(MultipartModelMessage(["", ""])),
    ]

    assert events_to_responses_input(history, PydanticSerializer()) == [
        {"role": "user", "content": [{"type": "input_text", "text": "Explain"}]},
    ]


def test_completions_convert_messages_replays_multipart_message() -> None:
    history = [
        ModelRequest([TextInput("Explain")]),
        ModelResponse(MultipartModelMessage(["First part. ", "Second part."])),
    ]

    assert convert_messages(["You are helpful."], history, PydanticSerializer()) == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Explain"},
        {"role": "assistant", "content": "First part. Second part."},
    ]
