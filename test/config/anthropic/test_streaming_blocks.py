# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Check events emitted from Anthropic's real SSE parser with a mocked HTTP response."""

import json

import httpx2
import pytest
from anthropic.types import (
    CitationCharLocation,
    ContainerUploadBlock,
    ContentBlock,
    Message,
    RedactedThinkingBlock,
    ServerToolUseBlock,
    TextBlock,
    ThinkingBlock,
    Usage,
)
from fast_depends.pydantic import PydanticSerializer

from ag2 import Context
from ag2.config.anthropic import AnthropicConfig
from ag2.config.anthropic.events import (
    AnthropicContainerUploadEvent,
    AnthropicModelResponse,
    AnthropicRedactedThinkingObservation,
    AnthropicServerToolCallEvent,
)
from ag2.config.anthropic.mappers import convert_messages
from ag2.events import ModelMessage, ModelMessageChunk, ModelReasoning, ModelResponse
from ag2.knowledge import EventLogWriter, MemoryKnowledgeStore
from test.config.anthropic._helpers import Events, MessagesAPI, call_with_mocked_response, send, stream_response


def _message(block: ContentBlock) -> Message:
    return Message(
        id="msg_1",
        type="message",
        role="assistant",
        model="claude-sonnet-5",
        content=[block],
        usage=Usage(input_tokens=1, output_tokens=1),
        stop_reason="end_turn",
    )


async def _reload_response(context: Context, response: ModelResponse) -> AnthropicModelResponse:
    log = EventLogWriter(MemoryKnowledgeStore())
    await log.persist(context.stream.id, [response])
    [record] = await log.load(context.stream.id)
    assert record.type_name == "ag2.config.anthropic.events.AnthropicModelResponse"
    return AnthropicModelResponse.from_dict(record.data)


@pytest.mark.asyncio
@pytest.mark.parametrize("text_in_start", [False, True], ids=["text-delta", "text-in-start"])
async def test_text_is_streamed_once_regardless_of_how_it_arrives(context: Context, text_in_start: bool) -> None:
    message = _message(TextBlock(type="text", text="Answer."))
    chunks = Events[ModelMessageChunk]()
    context.stream.where(ModelMessageChunk).subscribe(chunks.record)
    response = await call_with_mocked_response(
        stream_response(message, text_in_start=text_in_start), context, streaming=True
    )

    assert chunks == [ModelMessageChunk("Answer.")]
    assert response.content == "Answer."


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_reasoning_is_separate_from_answer_text(context: Context, streaming: bool) -> None:
    message = _message(ThinkingBlock(type="thinking", thinking="Check the facts", signature="signed"))
    message.content.append(TextBlock(type="text", text="Answer"))
    reasoning = Events[ModelReasoning]()
    context.stream.where(ModelReasoning).subscribe(reasoning.record)
    reply = stream_response(message) if streaming else httpx2.Response(200, json=message.model_dump(mode="json"))
    result = await call_with_mocked_response(reply, context, streaming=streaming)
    assert result.message == ModelMessage("Answer")
    assert reasoning == (
        [ModelReasoning("Check"), ModelReasoning(" the facts")] if streaming else [ModelReasoning("Check the facts")]
    )


@pytest.mark.asyncio
async def test_textless_final_slice_closes_a_streamed_pause(
    context: Context, config: AnthropicConfig, api: MessagesAPI
) -> None:
    pause = _message(TextBlock(type="text", text="Searching"))
    pause.stop_reason = "pause_turn"
    final = _message(ContainerUploadBlock(type="container_upload", file_id="file_1"))
    api.replies.extend([pause, final])
    messages = Events[ModelMessage]()
    context.stream.where(ModelMessage).subscribe(messages.record)
    response = await send(config.copy(streaming=True).create(), context)
    assert response.message is None
    assert messages == [ModelMessage("Searching"), ModelMessage("")]


@pytest.mark.asyncio
async def test_overlapping_block_starts_are_rejected(context: Context) -> None:
    message = _message(TextBlock(type="text", text="First"))
    message.content.append(TextBlock(type="text", text="Second"))
    frames = stream_response(message).text.split("\n\n")
    del frames[next(i for i, frame in enumerate(frames) if frame.startswith("event: content_block_stop"))]
    reply = httpx2.Response(200, text="\n\n".join(frames), headers={"content-type": "text/event-stream"})
    with pytest.raises(httpx2.RemoteProtocolError, match="previous block closed"):
        await call_with_mocked_response(reply, context, streaming=True)


@pytest.mark.asyncio
async def test_server_tool_use_input_is_accumulated(context: Context) -> None:
    block = ServerToolUseBlock(id="srvtoolu_1", name="web_search", input={}, type="server_tool_use")
    reply = stream_response(_message(block), input_deltas={0: ['{"query": "capital ', 'of Iceland"}']})
    await call_with_mocked_response(reply, context, streaming=True)

    [call] = [e for e in await context.stream.history.get_events() if isinstance(e, AnthropicServerToolCallEvent)]
    assert call.block == ServerToolUseBlock(
        id="srvtoolu_1", name="web_search", input={"query": "capital of Iceland"}, type="server_tool_use"
    )
    assert call.arguments == '{"query": "capital of Iceland"}'


@pytest.mark.asyncio
async def test_redacted_thinking_is_recorded(context: Context) -> None:
    block = RedactedThinkingBlock(data="EroBCkYIBBgCKkA...", type="redacted_thinking")
    await call_with_mocked_response(stream_response(_message(block)), context, streaming=True)

    assert AnthropicRedactedThinkingObservation(block=block) in await context.stream.history.get_events()


@pytest.mark.asyncio
async def test_container_upload_is_recorded(context: Context) -> None:
    block = ContainerUploadBlock(file_id="file_011CQ7", type="container_upload")
    await call_with_mocked_response(stream_response(_message(block)), context, streaming=True)

    [event] = [e for e in await context.stream.history.get_events() if isinstance(e, AnthropicContainerUploadEvent)]
    assert event.file_id == "file_011CQ7"


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", ["", ',"text":"Not assistant text"'], ids=["missing-text", "with-text"])
async def test_unrecognized_block_does_not_break_text_or_reload(
    context: Context, caplog: pytest.LogCaptureFixture, extra: str
) -> None:
    block = ContainerUploadBlock(file_id="file_011CQ7", type="container_upload")
    message = _message(block)
    message.content.extend([TextBlock(type="text", text="Part one. "), TextBlock(type="text", text="Part two.")])
    raw = stream_response(message).text.replace(
        '"type":"container_upload"', f'"type":"something_anthropic_adds_next"{extra}'
    )
    reply = httpx2.Response(200, text=raw, headers={"content-type": "text/event-stream"})
    with caplog.at_level("WARNING"):
        response = await call_with_mocked_response(reply, context, streaming=True)
    restored = await _reload_response(context, response)

    assert "something_anthropic_adds_next" in caplog.text
    assert response.content == restored.content == "Part one. Part two."


@pytest.mark.asyncio
async def test_unknown_block_does_not_stream_its_text_delta(context: Context) -> None:
    message = _message(TextBlock(type="text", text="Unknown delta"))
    message.content.append(TextBlock(type="text", text="Real answer"))
    body = stream_response(message).text.replace('"type":"text"', '"type":"future_block"', 1)
    reply = httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})
    chunks = Events[ModelMessageChunk]()
    context.stream.where(ModelMessageChunk).subscribe(chunks.record)
    response = await call_with_mocked_response(reply, context, streaming=True)

    assert chunks == [ModelMessageChunk("Real answer")]
    assert response.content == "Real answer"


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["json", "sse"])
async def test_unsigned_thinking_is_not_saved_for_replay(context: Context, streaming: bool) -> None:
    message = _message(ThinkingBlock(type="thinking", thinking="Unsaved thinking", signature=""))
    message.content.extend([TextBlock(type="text", text="Real "), TextBlock(type="text", text="answer")])
    if streaming:
        reply = stream_response(message)
    else:
        payload = message.model_dump(mode="json")
        del payload["content"][0]["signature"]
        reply = httpx2.Response(200, json=payload)
    response = await call_with_mocked_response(reply, context, streaming=streaming)
    restored = await _reload_response(context, response)

    assert convert_messages([restored], PydanticSerializer()) == [
        {"role": "assistant", "content": [{"type": "text", "text": "Real "}, {"type": "text", "text": "answer"}]}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["json", "sse"])
async def test_single_text_citation_replays_as_request_param_after_reload(context: Context, streaming: bool) -> None:
    citation = CitationCharLocation(
        type="char_location",
        cited_text="Source",
        document_index=0,
        start_char_index=0,
        end_char_index=6,
        file_id="file_response_only",
    )
    message = _message(TextBlock(type="text", text="Answer", citations=[citation]))
    reply = stream_response(message) if streaming else httpx2.Response(200, json=message.model_dump(mode="json"))
    response = await call_with_mocked_response(reply, context, streaming=streaming)
    restored = await _reload_response(context, response)

    assert convert_messages([restored], PydanticSerializer()) == [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "Answer",
                    "citations": [
                        {
                            "type": "char_location",
                            "cited_text": "Source",
                            "document_index": 0,
                            "document_title": None,
                            "start_char_index": 0,
                            "end_char_index": 6,
                        }
                    ],
                }
            ],
        }
    ]


@pytest.mark.asyncio
async def test_missing_citation_does_not_discard_valid_text(context: Context) -> None:
    body = stream_response(_message(TextBlock(type="text", text="Answer"))).text.replace(
        "event: content_block_stop\n",
        'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
        '"delta":{"type":"citations_delta"}}\n\nevent: content_block_stop\n',
    )
    reply = httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})

    response = await call_with_mocked_response(reply, context, streaming=True)

    assert response.content == "Answer"


@pytest.mark.asyncio
@pytest.mark.parametrize("nonempty_start", [True, False], ids=["nonempty-start", "unclosed-block"])
async def test_stream_rejects_invalid_message_framing(context: Context, nonempty_start: bool) -> None:
    frames = stream_response(_message(TextBlock(type="text", text="Answer"))).text.strip().split("\n\n")
    if nonempty_start:
        event, data = frames[0].split("\ndata: ", 1)
        start = json.loads(data)
        start["message"]["content"] = [{"type": "text", "text": "Unexpected"}]
        frames[0] = f"{event}\ndata: {json.dumps(start)}"
    else:
        frames = [frame for frame in frames if not frame.startswith("event: content_block_stop")]
    reply = httpx2.Response(200, text="\n\n".join(frames) + "\n\n", headers={"content-type": "text/event-stream"})
    chunks = Events[ModelMessageChunk]()
    context.stream.where(ModelMessageChunk).subscribe(chunks.record)

    with pytest.raises(httpx2.RemoteProtocolError, match="message_start" if nonempty_start else "blocks closed"):
        await call_with_mocked_response(reply, context, streaming=True)
    assert chunks == ([] if nonempty_start else [ModelMessageChunk("Answer")])


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["start", "stop", "delta"])
@pytest.mark.parametrize("invalid_index", [0, -1, -3, 5], ids=["reused", "negative-alias", "underflow", "overflow"])
async def test_stream_rejects_invalid_block_index(context: Context, kind: str, invalid_index: int) -> None:
    message = _message(TextBlock(type="text", text="Answer"))
    message.content.append(ThinkingBlock(type="thinking", thinking="Reasoning", signature="signed"))
    frames = stream_response(message).text.strip().split("\n\n")
    for i, frame in enumerate(frames):
        event, data = frame.split("\ndata: ", 1)
        payload = json.loads(data)
        if payload["type"] == f"content_block_{kind}" and payload["index"] == 1:
            payload["index"] = invalid_index
            frames[i] = f"{event}\ndata: {json.dumps(payload)}"
            break
    reply = httpx2.Response(200, text="\n\n".join(frames) + "\n\n", headers={"content-type": "text/event-stream"})

    with pytest.raises(httpx2.RemoteProtocolError, match="block index"):
        await call_with_mocked_response(reply, context, streaming=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ['{"query": "capi', "[]", "null"], ids=["truncated", "array", "null"])
async def test_invalid_server_tool_input_does_not_fail_the_turn(
    context: Context, caplog: pytest.LogCaptureFixture, raw: str
) -> None:
    block = ServerToolUseBlock(id="srvtoolu_1", name="web_search", input={}, type="server_tool_use")
    reply = stream_response(_message(block), input_deltas={0: [raw]})
    with caplog.at_level("WARNING"):
        response = await call_with_mocked_response(reply, context, streaming=True)

    [call] = [e for e in await context.stream.history.get_events() if isinstance(e, AnthropicServerToolCallEvent)]
    assert call.block == block
    assert "srvtoolu_1" in caplog.text
    restored = await _reload_response(context, response)
    assert convert_messages([restored], PydanticSerializer()) == [
        {
            "role": "assistant",
            "content": [{"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}}],
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw",
    ["!", '{"n": ' + "1" * 5000 + "}", '{"n": ' + "[" * 2000 + "0" + "]" * 2000 + "}"],
    ids=["invalid-token", "overlong-integer", "deeply-nested"],
)
async def test_sdk_json_parse_failure_does_not_publish_a_tool_call(context: Context, raw: str) -> None:
    block = ServerToolUseBlock(id="srvtoolu_1", name="web_search", input={}, type="server_tool_use")
    reply = stream_response(_message(block), input_deltas={0: [raw]})

    with pytest.raises(ValueError, match="Unable to parse tool parameter JSON"):
        await call_with_mocked_response(reply, context, streaming=True)

    assert not any(
        isinstance(event, AnthropicServerToolCallEvent) for event in await context.stream.history.get_events()
    )
