# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from fast_depends.pydantic import PydanticSerializer
from xai_sdk.chat import assistant, system, tool_result, user
from xai_sdk.proto import chat_pb2, sample_pb2

from ag2 import Agent, Context, ToolResult
from ag2.config.xai import XAIAssistantEvent, XAIConfig
from ag2.events import (
    BaseEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolResultEvent,
    ToolResultsEvent,
)
from test.config._helpers import search_docs

from ._helpers import ChatServer, completion


@pytest.mark.asyncio
class TestHistoryOrder:
    @pytest.mark.parametrize("with_tool", [False, True])
    async def test_history_reaches_sdk_in_conversation_order(
        self, context: Context, xai_config: XAIConfig, chat_server: ChatServer, with_tool: bool
    ) -> None:
        call = ToolCallEvent(id="call-1", name="weather", arguments='{"city":"Paris"}')
        content = "Checking the weather" if with_tool else "Hello"
        first = assistant(content)
        if with_tool:
            first.tool_calls.add(
                id=call.id,
                type=chat_pb2.TOOL_CALL_TYPE_CLIENT_SIDE_TOOL,
                function=chat_pb2.FunctionCall(name=call.name, arguments=call.arguments),
            )
        first.encrypted_content = "opaque-provider-state"
        first.reasoning_content = "Checking the available information"
        first_proto = chat_pb2.GetChatCompletionResponse(
            outputs=[
                chat_pb2.CompletionOutput(
                    message=chat_pb2.CompletionMessage(
                        role=first.role,
                        content=content,
                        tool_calls=first.tool_calls,
                        encrypted_content=first.encrypted_content,
                        reasoning_content=first.reasoning_content,
                    )
                )
            ],
        )
        second_proto = completion("It is sunny")
        history: list[BaseEvent] = [
            ModelRequest([TextInput("Hello")]),
            XAIAssistantEvent(proto_bytes=first_proto.SerializeToString()),
            ModelResponse(ModelMessage(content), tool_calls=ToolCallsEvent([call] if with_tool else [])),
        ]
        expected = [system("Be helpful"), user("Hello"), first]
        if with_tool:
            history.append(ToolResultsEvent([ToolResultEvent.from_call(call, ToolResult("sunny"))]))
            expected.append(tool_result("sunny", tool_call_id=call.id))
        else:
            history.append(ModelRequest([TextInput("How is the weather?")]))
            expected.append(user("How is the weather?"))
        history.extend([
            XAIAssistantEvent(proto_bytes=second_proto.SerializeToString()),
            ModelResponse(ModelMessage("It is sunny")),
            ModelRequest([TextInput("What about tomorrow?")]),
        ])
        second = assistant("It is sunny")
        second.reasoning_content = ""
        second.encrypted_content = ""
        expected.extend([second, user("What about tomorrow?")])
        context.prompt.append("Be helpful")
        chat_server.responses = [completion("Rain")]

        response = await xai_config.create()(
            messages=history, context=context, tools=[], response_schema=None, serializer=PydanticSerializer()
        )

        assert response.message == ModelMessage("Rain")
        assert chat_server.requests == [chat_pb2.GetCompletionsRequest(model="grok-4-fast", n=1, messages=expected)]

    async def test_agent_replays_native_call_before_tool_result(
        self, xai_config: XAIConfig, chat_server: ChatServer
    ) -> None:
        call = chat_pb2.ToolCall(
            id="call-1",
            type=chat_pb2.TOOL_CALL_TYPE_CLIENT_SIDE_TOOL,
            function=chat_pb2.FunctionCall(name="search_docs", arguments='{"query":"xai","limit":2}'),
        )
        chat_server.responses = [
            completion("Searching", tool_calls=[call], finish_reason=sample_pb2.REASON_TOOL_CALLS),
            completion("Two matches"),
        ]
        agent = Agent("assistant", config=xai_config, tools=[search_docs])

        reply = await agent.ask("Find xai")

        assert reply.body == "Two matches"
        [first, second] = chat_server.requests
        assert list(first.messages) == [user("Find xai")]
        replay = assistant("Searching")
        replay.reasoning_content = ""
        replay.tool_calls.append(call)
        assert list(second.messages) == [
            user("Find xai"),
            replay,
            tool_result("Found 2 results for xai", tool_call_id="call-1"),
        ]
