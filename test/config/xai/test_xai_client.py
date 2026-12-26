# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import pytest
from dirty_equals import IsPartialDict
from fast_depends.pydantic import PydanticSerializer
from google.protobuf.timestamp_pb2 import Timestamp
from xai_sdk.chat import system, user
from xai_sdk.proto import chat_pb2, sample_pb2, usage_pb2

from ag2 import Context, MemoryStream, tool
from ag2.config.xai import XAIAssistantEvent, XAIConfig
from ag2.config.xai.mappers import tool_to_api
from ag2.events import (
    BuiltinToolCallEvent,
    ModelMessage,
    ModelMessageChunk,
    ModelReasoning,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    Usage,
)
from ag2.response import PromptedSchema, ResponseSchema
from ag2.tools import CodeExecutionTool
from test.config._helpers import search_docs

from ._helpers import ChatServer, completion


def _chunk(
    content: str = "",
    *,
    reasoning: str = "",
    tool_calls: list[chat_pb2.ToolCall] | None = None,
    finish_reason: sample_pb2.FinishReason = sample_pb2.REASON_INVALID,
    usage: usage_pb2.SamplingUsage | None = None,
) -> chat_pb2.GetChatCompletionChunk:
    return chat_pb2.GetChatCompletionChunk(
        model="grok-resolved",
        created=Timestamp(seconds=123),
        outputs=[
            chat_pb2.CompletionOutputChunk(
                finish_reason=finish_reason,
                delta=chat_pb2.Delta(
                    role=chat_pb2.ROLE_ASSISTANT, content=content, reasoning_content=reasoning, tool_calls=tool_calls
                ),
            )
        ],
        usage=usage,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["sample", "stream"])
class TestXAIClient:
    async def test_reply_and_ordered_events(
        self, context: Context, xai_config: XAIConfig, chat_server: ChatServer, streaming: bool
    ) -> None:
        proto = completion("Hello, world!", reasoning="Thinking")
        proto.created.CopyFrom(Timestamp(seconds=123))
        if streaming:
            chat_server.chunks = [
                _chunk(reasoning="Thinking"),
                _chunk("Hello, "),
                _chunk("world!"),
                _chunk(finish_reason=sample_pb2.REASON_STOP, usage=proto.usage),
            ]
        else:
            chat_server.responses = [proto]
        client = xai_config.copy(streaming=streaming).create()
        stream = MemoryStream(persist_all=True)

        response = await client(
            messages=[ModelRequest([TextInput("hello")])],
            context=replace(context, stream=stream),
            tools=[],
            response_schema=None,
            serializer=PydanticSerializer(),
        )

        assert chat_server.requests == [
            chat_pb2.GetCompletionsRequest(model="grok-4-fast", n=1, messages=[user("hello")])
        ]
        assert response == ModelResponse(
            ModelMessage("Hello, world!"), usage=Usage(prompt_tokens=3, completion_tokens=5, total_tokens=8)
        )
        assert (response.provider, response.model, response.finish_reason) == ("xai", "grok-resolved", "stop")
        events = list(await stream.history.get_events())
        assert events == [
            ModelReasoning("Thinking"),
            *([ModelMessageChunk("Hello, "), ModelMessageChunk("world!")] if streaming else []),
            ModelMessage("Hello, world!"),
            XAIAssistantEvent(proto_bytes=proto.SerializeToString()),
        ]
        replay = events[-1]
        assert isinstance(replay, XAIAssistantEvent)
        assert (replay.model, replay.finish_reason) == ("grok-resolved", "stop")

    async def test_client_calls_returned_and_builtin_calls_emitted_once(
        self, context: Context, xai_config: XAIConfig, chat_server: ChatServer, streaming: bool
    ) -> None:
        [function] = await tool(search_docs).schemas(context)
        [builtin] = await CodeExecutionTool().schemas(context)
        calls = [
            chat_pb2.ToolCall(
                id="hosted",
                type=chat_pb2.TOOL_CALL_TYPE_CODE_EXECUTION_TOOL,
                function=chat_pb2.FunctionCall(name="code_execution", arguments='{"code":"1 + 1"}'),
            ),
            chat_pb2.ToolCall(
                id="local",
                type=chat_pb2.TOOL_CALL_TYPE_CLIENT_SIDE_TOOL,
                function=chat_pb2.FunctionCall(name="search_docs", arguments='{"query":"xai"}'),
            ),
        ]
        proto = completion(tool_calls=calls, finish_reason=sample_pb2.REASON_TOOL_CALLS)
        if streaming:
            chat_server.chunks = [
                _chunk(
                    tool_calls=[
                        chat_pb2.ToolCall(function=chat_pb2.FunctionCall(name="partial", arguments="{}")),
                        *calls,
                    ]
                ),
                _chunk(tool_calls=calls, finish_reason=sample_pb2.REASON_TOOL_CALLS, usage=proto.usage),
            ]
        else:
            chat_server.responses = [proto]
        client = xai_config.copy(streaming=streaming).create()
        stream = MemoryStream(persist_all=True)

        response = await client(
            messages=[ModelRequest([TextInput("search")])],
            context=replace(context, stream=stream),
            tools=[function, builtin],
            response_schema=None,
            serializer=PydanticSerializer(),
        )

        assert chat_server.requests == [
            chat_pb2.GetCompletionsRequest(
                model="grok-4-fast", n=1, messages=[user("search")], tools=[tool_to_api(function), tool_to_api(builtin)]
            )
        ]
        assert response == ModelResponse(
            tool_calls=ToolCallsEvent([ToolCallEvent(id="local", name="search_docs", arguments='{"query":"xai"}')]),
            usage=Usage(prompt_tokens=3, completion_tokens=5, total_tokens=8),
        )
        assert (response.provider, response.model, response.finish_reason) == ("xai", "grok-resolved", "tool_calls")
        [hosted, replay] = await stream.history.get_events()
        assert hosted == BuiltinToolCallEvent(id="hosted", name="code_execution", arguments='{"code":"1 + 1"}')
        assert isinstance(replay, XAIAssistantEvent)
        assert (replay.model, replay.finish_reason) == ("grok-resolved", "tool_calls")


@pytest.mark.asyncio
class TestStreamWithoutMetadata:
    async def test_empty_stream_does_not_invent_response_events(
        self, context: Context, xai_config: XAIConfig, chat_server: ChatServer
    ) -> None:
        stream = MemoryStream(persist_all=True)

        response = await xai_config.copy(streaming=True).create()(
            messages=[ModelRequest([TextInput("hello")])],
            context=replace(context, stream=stream),
            tools=[],
            response_schema=None,
            serializer=PydanticSerializer(),
        )

        assert chat_server.requests == [
            chat_pb2.GetCompletionsRequest(model="grok-4-fast", n=1, messages=[user("hello")])
        ]
        assert response == ModelResponse()
        assert (response.provider, response.model, response.finish_reason) == ("xai", None, None)
        assert list(await stream.history.get_events()) == []

    async def test_text_without_usage_or_resolved_model(
        self, context: Context, xai_config: XAIConfig, chat_server: ChatServer
    ) -> None:
        chat_server.chunks = [
            chat_pb2.GetChatCompletionChunk(
                outputs=[
                    chat_pb2.CompletionOutputChunk(
                        finish_reason=sample_pb2.REASON_STOP,
                        delta=chat_pb2.Delta(role=chat_pb2.ROLE_ASSISTANT, content="Hello"),
                    )
                ]
            )
        ]

        response = await xai_config.copy(streaming=True).create()(
            messages=[ModelRequest([TextInput("hello")])],
            context=context,
            tools=[],
            response_schema=None,
            serializer=PydanticSerializer(),
        )

        assert response == ModelResponse(ModelMessage("Hello"), usage=Usage())
        assert (response.provider, response.model, response.finish_reason) == ("xai", None, "stop")


@pytest.mark.asyncio
class TestResponseFormat:
    async def test_native_json_schema(self, context: Context, xai_config: XAIConfig, chat_server: ChatServer) -> None:
        chat_server.responses = [completion('{"data":42}')]

        response = await xai_config.create()(
            messages=[ModelRequest([TextInput("number?")])],
            context=context,
            tools=[],
            response_schema=ResponseSchema(int, name="N"),
            serializer=PydanticSerializer(),
        )

        assert response.message == ModelMessage('{"data":42}')
        [request] = chat_server.requests
        assert list(request.messages) == [user("number?")]
        response_format = request.response_format
        assert response_format.format_type == chat_pb2.FORMAT_TYPE_JSON_SCHEMA
        assert json.loads(response_format.schema) == IsPartialDict({
            "type": "object",
            "properties": {"data": IsPartialDict({"type": "integer"})},
            "required": ["data"],
            "additionalProperties": False,
        })

    async def test_prompted_schema_appends_instructions_instead_of_native_format(
        self, context: Context, xai_config: XAIConfig, chat_server: ChatServer
    ) -> None:
        context.prompt.append("Be helpful")
        chat_server.responses = [completion('{"data":42}')]

        response = await xai_config.create()(
            messages=[ModelRequest([TextInput("number?")])],
            context=context,
            tools=[],
            response_schema=PromptedSchema(int, prompt_template="Return a JSON object"),
            serializer=PydanticSerializer(),
        )

        assert response.message == ModelMessage('{"data":42}')
        assert chat_server.requests == [
            chat_pb2.GetCompletionsRequest(
                model="grok-4-fast", n=1, messages=[system("Be helpful\nReturn a JSON object"), user("number?")]
            )
        ]
        assert context.prompt == ["Be helpful"]
