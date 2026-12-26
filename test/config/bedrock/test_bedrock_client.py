# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from botocore.parsers import ResponseParserError
from dirty_equals import IsPartialDict

from ag2 import Agent, Context, MemoryStream, ToolResult, tool
from ag2.config.bedrock import BedrockReasoningResponse
from ag2.events import (
    ModelMessage,
    ModelMessageChunk,
    ModelReasoning,
    ModelResponse,
    MultipartModelMessage,
    ToolCallEvent,
    ToolCallsEvent,
    ToolResultEvent,
    Usage,
)
from test.config._helpers import recording
from test.config.bedrock._helpers import FakeBedrock, ask, make_converse_response


@pytest.mark.asyncio
@pytest.mark.parametrize(("streaming", "operation"), [(False, "converse"), (True, "converse-stream")])
async def test_minimal_request(bedrock: FakeBedrock, context: Context, streaming: bool, operation: str) -> None:
    response, events = await ask(bedrock.config(streaming=streaming), context)

    assert response.content == "ok"
    assert (response.model, response.provider, response.finish_reason) == ("m1", "bedrock", "end_turn")
    assert events == ([ModelMessageChunk("ok"), ModelMessage("ok")] if streaming else [ModelMessage("ok")])
    [request] = bedrock.requests
    assert request.path == f"/model/m1/{operation}"
    assert request.body == {"messages": [{"role": "user", "content": [{"text": "hello"}]}]}


def search_docs(query: str) -> str:
    """Search documentation by query."""
    return f"Found {query}"


@pytest.mark.asyncio
async def test_tool_spec_and_result_round_trip(bedrock: FakeBedrock) -> None:
    call = {"toolUse": {"toolUseId": "tc_1", "name": "search_docs", "input": {"query": "guide"}}}
    bedrock.response = make_converse_response([call], stop_reason="tool_use")
    agent = Agent("docs", config=bedrock.config(), tools=[search_docs])

    reply = await agent.ask("Find the guide")

    assert reply.body == "ok"
    first, follow_up = bedrock.requests
    tools = {
        "tools": [
            {
                "toolSpec": {
                    "name": "search_docs",
                    "description": "Search documentation by query.",
                    "inputSchema": {
                        "json": {
                            "type": "object",
                            "properties": {"query": {"title": "Query", "type": "string"}},
                            "required": ["query"],
                        }
                    },
                }
            }
        ]
    }
    assert first.body == {"messages": [{"role": "user", "content": [{"text": "Find the guide"}]}], "toolConfig": tools}
    assert follow_up.body == {
        "messages": [
            *first.messages,
            {"role": "assistant", "content": [call]},
            {"role": "user", "content": [{"toolResult": {"toolUseId": "tc_1", "content": [{"text": "Found guide"}]}}]},
        ],
        "toolConfig": tools,
    }


@pytest.mark.asyncio
async def test_system_prompt_lands_in_system_param(bedrock: FakeBedrock, context: Context) -> None:
    context.prompt.extend(["You are helpful.", "Be brief."])

    await ask(bedrock.config(), context)

    assert bedrock.body == IsPartialDict({"system": [{"text": "You are helpful.\nBe brief."}]})


@pytest.mark.asyncio
async def test_non_streaming_response(bedrock: FakeBedrock, context: Context) -> None:
    bedrock.response = make_converse_response(
        content=[
            {"text": "The answer is 42."},
            {"toolUse": {"toolUseId": "tc_1", "name": "search_docs", "input": {"query": "x"}}},
        ],
        stop_reason="tool_use",
        usage={"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    )

    result, events = await ask(bedrock.config(), context, tools=await tool(search_docs).schemas(context))

    assert result == ModelResponse(
        MultipartModelMessage(["The answer is 42."]),
        tool_calls=ToolCallsEvent([ToolCallEvent(id="tc_1", name="search_docs", arguments='{"query": "x"}')]),
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    assert (result.model, result.provider, result.finish_reason) == ("m1", "bedrock", "tool_use")
    assert events == [ModelMessage("The answer is 42.")]


def finish() -> str:
    return "executed"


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
    stream = MemoryStream()
    events = recording(stream)

    reply = await Agent("bedrock", config=bedrock.config()).ask("hello", stream=stream)

    assert reply.body == "First paragraph.\n\nSecond paragraph."
    assert [event for event in events if isinstance(event, ModelMessage)] == [ModelMessage(reply.body)]
    assert reply.response == ModelResponse(
        MultipartModelMessage(["First paragraph.", "\n\nSecond paragraph."]),
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


@pytest.mark.asyncio
async def test_non_streaming_reasoning_content(bedrock: FakeBedrock, context: Context) -> None:
    bedrock.response = make_converse_response(
        content=[
            {"reasoningContent": {"reasoningText": {"text": "thinking..."}}},
            {"text": "done"},
        ],
    )

    response, events = await ask(bedrock.config(), context)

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
    async def test_text_chunks(self, bedrock: FakeBedrock, context: Context) -> None:
        bedrock.stream_events = [
            ("messageStart", {"role": "assistant"}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "Hello "}}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "world"}}),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            ("messageStop", {"stopReason": "end_turn"}),
            ("metadata", {"usage": {"inputTokens": 4, "outputTokens": 2, "totalTokens": 6}, "metrics": {}}),
        ]

        result, events = await ask(bedrock.config(streaming=True), context)

        assert result.content == "Hello world"
        assert result.usage == Usage(prompt_tokens=4, completion_tokens=2, total_tokens=6)
        assert result.finish_reason == "end_turn"
        assert events == [ModelMessageChunk("Hello "), ModelMessageChunk("world"), ModelMessage("Hello world")]

    async def test_interleaved_tool_calls_follow_block_index_order(
        self, bedrock: FakeBedrock, context: Context
    ) -> None:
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

        result, events = await ask(bedrock.config(streaming=True), context)

        assert events == []
        assert result == ModelResponse(
            tool_calls=ToolCallsEvent([
                ToolCallEvent(id="tc_1", name="alpha", arguments='{"a" :  1}'),
                ToolCallEvent(id="tc_2", name="beta", arguments='{"b": 2}'),
            ])
        )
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
        agent = Agent("bedrock", config=bedrock.config(streaming=True), tools=[finish])

        reply = await agent.ask("Finish.")

        assert reply.body == "ok"
        _, follow_up = bedrock.requests
        assert follow_up.messages == [
            {"role": "user", "content": [{"text": "Finish."}]},
            {"role": "assistant", "content": [{"toolUse": {"toolUseId": "tc_1", "name": "finish", "input": {}}}]},
            {"role": "user", "content": [{"toolResult": {"toolUseId": "tc_1", "content": [{"text": "executed"}]}}]},
        ]

    async def test_empty_tool_input_falls_back_to_empty_object(self, bedrock: FakeBedrock, context: Context) -> None:
        bedrock.stream_events = [
            ("messageStart", {"role": "assistant"}),
            (
                "contentBlockStart",
                {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "tc_1", "name": "noop"}}},
            ),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            ("messageStop", {"stopReason": "tool_use"}),
        ]

        result, _ = await ask(bedrock.config(streaming=True), context)

        assert result.tool_calls == ToolCallsEvent([ToolCallEvent(id="tc_1", name="noop", arguments="{}")])

    async def test_reasoning_delta(self, bedrock: FakeBedrock, context: Context) -> None:
        bedrock.stream_events = [
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "hmm"}}}),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"text": "answer"}}),
            ("contentBlockStop", {"contentBlockIndex": 1}),
            ("messageStop", {"stopReason": "end_turn"}),
        ]

        response, events = await ask(bedrock.config(streaming=True), context)

        assert events == [ModelReasoning("hmm"), ModelMessageChunk("answer"), ModelMessage("answer")]
        assert isinstance(response, BedrockReasoningResponse)
        assert response.replay_blocks == [{"reasoningContent": {"reasoningText": {"text": "hmm"}}}, {"text": "answer"}]

    @pytest.mark.parametrize(
        ("delta", "error"),
        [
            ({"toolUse": {"input": "{}"}}, "missing toolUse start"),
            ({"reasoningContent": {"futureVariant": "value"}}, "Unsupported Bedrock reasoning delta"),
        ],
    )
    async def test_invalid_first_delta(
        self, bedrock: FakeBedrock, context: Context, delta: dict[str, object], error: str
    ) -> None:
        bedrock.stream_events[1] = ("contentBlockDelta", {"contentBlockIndex": 0, "delta": delta})

        with pytest.raises(ValueError, match=error):
            await ask(bedrock.config(streaming=True), context)

    async def test_redacted_reasoning_cannot_mix_with_text(self, bedrock: FakeBedrock, context: Context) -> None:
        bedrock.stream_events[1:2] = [
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "hmm"}}}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": {"redactedContent": "YWJj"}}}),
        ]

        with pytest.raises(ValueError, match="mixed redacted content and reasoning text"):
            await ask(bedrock.config(streaming=True), context)

    @pytest.mark.parametrize(
        ("event", "frame", "error"),
        [
            ("contentBlockStart", {"contentBlockIndex": 0}, "unexpected contentBlockStart"),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "late"}}, "unexpected contentBlockDelta"),
            ("contentBlockStop", {"contentBlockIndex": 0}, "unexpected contentBlockStop"),
            ("messageStop", {"stopReason": "end_turn"}, "duplicate messageStop"),
        ],
    )
    async def test_content_after_message_stop_is_rejected(
        self, bedrock: FakeBedrock, context: Context, event: str, frame: dict[str, object], error: str
    ) -> None:
        bedrock.stream_events.append((event, frame))

        with pytest.raises(ValueError, match=error):
            await ask(bedrock.config(streaming=True), context)
