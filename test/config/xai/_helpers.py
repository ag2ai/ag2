# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import grpc
from xai_sdk.proto import chat_pb2, sample_pb2, usage_pb2


@asynccontextmanager
async def serve(handler: grpc.GenericRpcHandler) -> AsyncGenerator[str]:
    server = grpc.aio.server(handlers=[handler])
    port = server.add_secure_port("localhost:0", grpc.local_server_credentials())
    await server.start()
    try:
        yield f"localhost:{port}"
    finally:
        await server.stop(None)


@dataclass
class ChatServer:
    requests: list[chat_pb2.GetCompletionsRequest] = field(default_factory=list)
    responses: list[chat_pb2.GetChatCompletionResponse] = field(default_factory=list)
    chunks: list[chat_pb2.GetChatCompletionChunk] = field(default_factory=list)

    def handler(self) -> grpc.GenericRpcHandler:
        return grpc.method_handlers_generic_handler(
            "xai_api.Chat",
            {
                "GetCompletion": grpc.unary_unary_rpc_method_handler(
                    self.complete,
                    request_deserializer=chat_pb2.GetCompletionsRequest.FromString,
                    response_serializer=chat_pb2.GetChatCompletionResponse.SerializeToString,
                ),
                "GetCompletionChunk": grpc.unary_stream_rpc_method_handler(
                    self.stream,
                    request_deserializer=chat_pb2.GetCompletionsRequest.FromString,
                    response_serializer=chat_pb2.GetChatCompletionChunk.SerializeToString,
                ),
            },
        )

    async def complete(
        self, request: chat_pb2.GetCompletionsRequest, context: grpc.aio.ServicerContext
    ) -> chat_pb2.GetChatCompletionResponse:
        self.requests.append(request)
        return self.responses.pop(0)

    async def stream(
        self, request: chat_pb2.GetCompletionsRequest, context: grpc.aio.ServicerContext
    ) -> AsyncGenerator[chat_pb2.GetChatCompletionChunk]:
        self.requests.append(request)
        for chunk in self.chunks:
            yield chunk


def completion(
    content: str = "",
    *,
    reasoning: str = "",
    tool_calls: list[chat_pb2.ToolCall] | None = None,
    finish_reason: sample_pb2.FinishReason = sample_pb2.REASON_STOP,
) -> chat_pb2.GetChatCompletionResponse:
    return chat_pb2.GetChatCompletionResponse(
        model="grok-resolved",
        outputs=[
            chat_pb2.CompletionOutput(
                finish_reason=finish_reason,
                message=chat_pb2.CompletionMessage(
                    role=chat_pb2.ROLE_ASSISTANT,
                    content=content,
                    reasoning_content=reasoning,
                    tool_calls=tool_calls,
                ),
            )
        ],
        usage=usage_pb2.SamplingUsage(prompt_tokens=3, completion_tokens=5, total_tokens=8),
    )
