# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from botocore.parsers import ResponseParserError
from dirty_equals import IsPartialDict

from ag2 import Agent, MemoryStream, ToolResult
from ag2.config.bedrock import BedrockReasoningResponse
from ag2.events import (
    ModelMessage,
    ModelMessageChunk,
    ModelReasoning,
    MultipartModelMessage,
    ToolCallEvent,
    ToolResultEvent,
    Usage,
)
from ag2.testing import TestConfig
from test.config._helpers import make_tool
from test.config.bedrock._helpers import FakeBedrock, ask, make_converse_response, recording


@pytest.mark.asyncio
async def test_minimal_request(bedrock: FakeBedrock) -> None:
    await ask(bedrock.config())

    [request] = bedrock.requests
    assert request.path == "/model/m1/converse"
    assert request.body == {"messages": [{"role": "user", "content": [{"text": "hello"}]}]}


@pytest.mark.asyncio
async def test_tools_serialized_as_tool_spec(bedrock: FakeBedrock) -> None:
    await ask(bedrock.config(), tools=[make_tool().schema])

    assert bedrock.body == IsPartialDict({
        "toolConfig": {
            "tools": [
                {
                    "toolSpec": {
                        "name": "search_docs",
                        "description": "Search documentation by query.",
                        "inputSchema": {
                            "json": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "query": {"type": "string"},
                                    "limit": {"type": "integer", "minimum": 1},
                                },
                                "required": ["query"],
                            },
                        },
                    },
                }
            ],
        },
    })


@pytest.mark.asyncio
async def test_system_prompt_lands_in_system_param(bedrock: FakeBedrock) -> None:
    await ask(bedrock.config(), prompt=["You are helpful.", "Be brief."])

    assert bedrock.body == IsPartialDict({"system": [{"text": "You are helpful.\nBe brief."}]})


@pytest.mark.asyncio
async def test_non_streaming_response(bedrock: FakeBedrock) -> None:
    bedrock.response = make_converse_response(
        content=[
            {"text": "The answer is 42."},
            {"toolUse": {"toolUseId": "tc_1", "name": "search_docs", "input": {"query": "x"}}},
        ],
        stop_reason="tool_use",
        usage={"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    )

    result, events = await ask(bedrock.config())

    assert result.content == "The answer is 42."
    [call] = result.tool_calls.calls
    assert isinstance(call, ToolCallEvent)
    assert (call.id, call.name, call.arguments) == ("tc_1", "search_docs", '{"query": "x"}')
    assert result.usage == Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    assert result.model == "m1"
    assert result.provider == "bedrock"
    assert result.finish_reason == "tool_use"
    assert events == [ModelMessage("The answer is 42.")]


def _finish_without_arguments() -> ToolResult:
    return ToolResult("executed", final=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_input", [False, 0, [], "", None])
async def test_non_streaming_tool_input_must_be_an_object(bedrock: FakeBedrock, tool_input: object) -> None:
    bedrock.response = make_converse_response(
        stop_reason="tool_use",
        content=[{"toolUse": {"toolUseId": "tc_1", "name": "finish", "input": tool_input}}],
    )
    agent = Agent("bedrock", config=bedrock.config())
    agent.tool(_finish_without_arguments, name="finish")
    stream = MemoryStream()

    with pytest.raises(ValueError, match="Invalid Bedrock Converse tool input: expected a JSON object"):
        await agent.ask("Finish.", stream=stream)

    assert await stream.history.where(ToolResultEvent).all() == []


@pytest.mark.asyncio
async def test_non_streaming_mixed_reasoning_and_tool_block_does_not_execute_tools(bedrock: FakeBedrock) -> None:
    bedrock.response = make_converse_response(
        stop_reason="tool_use",
        content=[
            {
                "reasoningContent": {"reasoningText": {"text": "Check first.", "signature": "sig"}},
                "toolUse": {"toolUseId": "tc_1", "name": "finish", "input": {}},
            },
        ],
    )
    agent = Agent("bedrock", config=bedrock.config())
    agent.tool(_finish_without_arguments, name="finish")
    stream = MemoryStream()
    events = recording(stream)

    with pytest.raises(ResponseParserError, match="ContentBlock must have one and only one member set"):
        await agent.ask("Finish.", stream=stream)

    assert not any(isinstance(event, ToolCallEvent) for event in events)


@pytest.mark.asyncio
async def test_non_streaming_reply_preserves_text_parts(bedrock: FakeBedrock) -> None:
    bedrock.response = make_converse_response(
        content=[{"text": "First paragraph."}, {"text": ""}, {"text": "\n\nSecond paragraph."}],
    )
    response, events = await ask(bedrock.config())

    assert events == [ModelMessage("First paragraph.\n\nSecond paragraph.")]
    assert response.message == MultipartModelMessage(["First paragraph.", "\n\nSecond paragraph."])

    reply = await Agent("bedrock", config=TestConfig(response)).ask("hello")
    assert reply.body == "First paragraph.\n\nSecond paragraph."


@pytest.mark.asyncio
async def test_non_streaming_reasoning_content(bedrock: FakeBedrock) -> None:
    bedrock.response = make_converse_response(
        content=[
            {"reasoningContent": {"reasoningText": {"text": "thinking..."}}},
            {"text": "done"},
        ],
    )

    response, events = await ask(bedrock.config())

    assert events == [ModelReasoning("thinking..."), ModelMessage("done")]
    assert isinstance(response, BedrockReasoningResponse)
    assert response.replay_blocks == [
        {"reasoningContent": {"reasoningText": {"text": "thinking..."}}},
        {"text": "done"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_invalid_reasoning_tool_round_does_not_publish_final_message(
    bedrock: FakeBedrock, streaming: bool
) -> None:
    reasoning = "Check first."
    text = "Checking."
    bedrock.response = make_converse_response(
        stop_reason="tool_use",
        content=[
            {"reasoningContent": {"reasoningText": {"text": reasoning}}},
            {"text": text},
            {"toolUse": {"toolUseId": "tc_1", "name": "finish", "input": {}}},
        ],
    )
    bedrock.stream_events = [
        ("messageStart", {"role": "assistant"}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": reasoning}}}),
        ("contentBlockStop", {"contentBlockIndex": 0}),
        ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"text": text}}),
        ("contentBlockStop", {"contentBlockIndex": 1}),
        (
            "contentBlockStart",
            {"contentBlockIndex": 2, "start": {"toolUse": {"toolUseId": "tc_1", "name": "finish"}}},
        ),
        ("contentBlockStop", {"contentBlockIndex": 2}),
        ("messageStop", {"stopReason": "tool_use"}),
    ]
    agent = Agent(
        "bedrock", config=bedrock.config(model="anthropic.claude-3-7-sonnet-20250219-v1:0", streaming=streaming)
    )
    agent.tool(_finish_without_arguments, name="finish")
    stream = MemoryStream()
    events = recording(stream)

    with pytest.raises(ValueError, match="missing reasoning signature"):
        await agent.ask("Finish.", stream=stream)

    display = [event for event in events if isinstance(event, (ModelReasoning, ModelMessageChunk, ModelMessage))]
    assert display == ([ModelReasoning(reasoning), ModelMessageChunk(text)] if streaming else [])


@pytest.mark.asyncio
class TestStreaming:
    async def test_goes_to_converse_stream(self, bedrock: FakeBedrock) -> None:
        await ask(bedrock.config(streaming=True))

        [request] = bedrock.requests
        assert request.path == "/model/m1/converse-stream"

    async def test_text_chunks(self, bedrock: FakeBedrock) -> None:
        bedrock.stream_events = [
            ("messageStart", {"role": "assistant"}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "Hello "}}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "world"}}),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            ("messageStop", {"stopReason": "end_turn"}),
            ("metadata", {"usage": {"inputTokens": 4, "outputTokens": 2, "totalTokens": 6}, "metrics": {}}),
        ]

        result, events = await ask(bedrock.config(streaming=True))

        assert result.content == "Hello world"
        assert result.usage == Usage(prompt_tokens=4, completion_tokens=2, total_tokens=6)
        assert result.finish_reason == "end_turn"
        assert events == [ModelMessageChunk("Hello "), ModelMessageChunk("world"), ModelMessage("Hello world")]

    async def test_interleaved_tool_calls_follow_block_index_order(self, bedrock: FakeBedrock) -> None:
        bedrock.stream_events = [
            ("messageStart", {"role": "assistant"}),
            (
                "contentBlockStart",
                {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "tc_2", "name": "beta"}}},
            ),
            (
                "contentBlockStart",
                {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "tc_1", "name": "alpha"}}},
            ),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"toolUse": {"input": '{"a"'}}}),
            ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"b": 2}'}}}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"toolUse": {"input": " :  1}"}}}),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            ("contentBlockStop", {"contentBlockIndex": 1}),
            ("messageStop", {"stopReason": "tool_use"}),
        ]

        result, _ = await ask(bedrock.config(streaming=True))

        assert [(call.id, call.name, call.arguments) for call in result.tool_calls.calls] == [
            ("tc_1", "alpha", '{"a" :  1}'),
            ("tc_2", "beta", '{"b": 2}'),
        ]
        assert result.finish_reason == "tool_use"

    @pytest.mark.parametrize(
        ("event_type", "frame", "error", "match"),
        [
            pytest.param("contentBlockStart", {}, ValueError, "missing content block", id="missing-start"),
            pytest.param("contentBlockDelta", {}, ValueError, "missing content block", id="missing-delta"),
            pytest.param(
                "contentBlockDelta", {"delta": {}}, ResponseParserError, "ContentBlockDelta must have", id="empty-delta"
            ),
        ],
    )
    async def test_payloadless_slot_before_tool_does_not_execute_tools(
        self, bedrock: FakeBedrock, event_type: str, frame: dict[str, object], error: type[Exception], match: str
    ) -> None:
        bedrock.stream_events = [
            ("messageStart", {"role": "assistant"}),
            (event_type, {"contentBlockIndex": 0, **frame}),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            (
                "contentBlockStart",
                {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "tc_1", "name": "finish"}}},
            ),
            ("contentBlockStop", {"contentBlockIndex": 1}),
            ("messageStop", {"stopReason": "tool_use"}),
        ]
        agent = Agent("bedrock", config=bedrock.config(streaming=True))
        agent.tool(_finish_without_arguments, name="finish")
        stream = MemoryStream()
        events = recording(stream)

        with pytest.raises(error, match=match):
            await agent.ask("Finish.", stream=stream)

        assert not any(isinstance(event, ToolCallEvent) for event in events)

    @pytest.mark.parametrize(
        "start_positions",
        [
            pytest.param((0, 1), id="duplicate-before-content"),
            pytest.param((1,), id="first-start-after-content"),
            pytest.param((0, 4), id="start-after-message-stop"),
        ],
    )
    async def test_misplaced_message_start_does_not_execute_tools(
        self, bedrock: FakeBedrock, start_positions: tuple[int, ...]
    ) -> None:
        bedrock.stream_events = [
            (
                "contentBlockStart",
                {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "tc_1", "name": "finish"}}},
            ),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            ("messageStop", {"stopReason": "tool_use"}),
        ]
        for position in start_positions:
            bedrock.stream_events.insert(position, ("messageStart", {"role": "assistant"}))
        agent = Agent("bedrock", config=bedrock.config(streaming=True))
        agent.tool(_finish_without_arguments, name="finish")
        stream = MemoryStream()
        events = recording(stream)

        with pytest.raises(ValueError, match="duplicate or late messageStart"):
            await agent.ask("Finish.", stream=stream)

        assert not any(isinstance(event, ToolCallEvent) for event in events)

    async def test_text_only_reply_tolerates_duplicate_and_late_message_start(self, bedrock: FakeBedrock) -> None:
        bedrock.stream_events.insert(1, ("messageStart", {"role": "assistant"}))
        bedrock.stream_events.append(("messageStart", {"role": "assistant"}))

        reply = await Agent("bedrock", config=bedrock.config(streaming=True)).ask("Hello.")

        assert reply.body == "ok"

    async def test_tool_follow_up_omits_empty_text_block(self, bedrock: FakeBedrock) -> None:
        final_events = bedrock.stream_events
        bedrock.stream_events = [
            ("messageStart", {"role": "assistant"}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": ""}}),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            (
                "contentBlockStart",
                {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "tc_1", "name": "finish"}}},
            ),
            ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"toolUse": {"input": "{}"}}}),
            ("contentBlockStop", {"contentBlockIndex": 1}),
            ("messageStop", {"stopReason": "tool_use"}),
        ]
        agent = Agent("bedrock", config=bedrock.config(streaming=True))

        @agent.tool
        def finish() -> str:
            bedrock.stream_events = final_events
            return "executed"

        reply = await agent.ask("Finish.")

        assert reply.body == "ok"
        _, follow_up = bedrock.requests
        assert follow_up.body["messages"][1] == {
            "role": "assistant",
            "content": [{"toolUse": {"toolUseId": "tc_1", "name": "finish", "input": {}}}],
        }

    async def test_empty_tool_input_falls_back_to_empty_object(self, bedrock: FakeBedrock) -> None:
        bedrock.stream_events = [
            ("messageStart", {"role": "assistant"}),
            (
                "contentBlockStart",
                {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "tc_1", "name": "noop"}}},
            ),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            ("messageStop", {"stopReason": "tool_use"}),
        ]

        result, _ = await ask(bedrock.config(streaming=True))

        [call] = result.tool_calls.calls
        assert (call.id, call.name, call.arguments) == ("tc_1", "noop", "{}")

    async def test_reasoning_delta(self, bedrock: FakeBedrock) -> None:
        bedrock.stream_events = [
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "hmm"}}}),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"text": "answer"}}),
            ("contentBlockStop", {"contentBlockIndex": 1}),
            ("messageStop", {"stopReason": "end_turn"}),
        ]

        response, events = await ask(bedrock.config(streaming=True))

        assert events == [ModelReasoning("hmm"), ModelMessageChunk("answer"), ModelMessage("answer")]
        assert isinstance(response, BedrockReasoningResponse)
        assert response.replay_blocks == [{"reasoningContent": {"reasoningText": {"text": "hmm"}}}, {"text": "answer"}]

    async def test_missing_metadata_yields_empty_usage(self, bedrock: FakeBedrock) -> None:
        bedrock.stream_events = [
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "hi"}}),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            ("messageStop", {"stopReason": "end_turn"}),
        ]

        result, _ = await ask(bedrock.config(streaming=True))

        assert result.usage == Usage()
