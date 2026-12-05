# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import AsyncIterable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Any, Required, TypedDict, cast

from aiobotocore.session import AioSession
from botocore.config import Config as BotocoreConfig
from fast_depends.library.serializer import SerializerProto

from ag2.config.client import LLMClient
from ag2.context import ConversationContext
from ag2.events import (
    BaseEvent,
    ModelMessage,
    ModelMessageChunk,
    ModelReasoning,
    ModelResponse,
    MultipartModelMessage,
    ToolCallEvent,
    ToolCallsEvent,
    Usage,
)
from ag2.response import ResponseProto
from ag2.tools.schemas import ToolSchema

from .events import BedrockReasoningEvent
from .mappers import convert_messages, normalize_usage, response_proto_to_output_config, tool_to_api

if TYPE_CHECKING:
    from aiobotocore.config import AioConfig
    from types_aiobotocore_bedrock_runtime.type_defs import (
        ConverseResponseTypeDef,
        ConverseStreamOutputTypeDef,
        ConverseStreamRequestTypeDef,
        GuardrailStreamConfigurationTypeDef,
        InferenceConfigurationTypeDef,
        PerformanceConfigurationTypeDef,
        ReasoningContentBlockDeltaTypeDef,
        ReasoningContentBlockOutputTypeDef,
        ReasoningTextBlockTypeDef,
    )


class CreateOptions(TypedDict, total=False):
    model: Required[str]

    stream: bool
    max_tokens: int
    temperature: float
    top_p: float
    stop_sequences: list[str]
    additional_model_request_fields: Mapping[str, object]
    additional_model_response_field_paths: list[str]
    guardrail_config: "GuardrailStreamConfigurationTypeDef"
    performance_config: "PerformanceConfigurationTypeDef"
    request_metadata: dict[str, str]


class _ClientOptions(TypedDict, total=False):
    aws_access_key_id: str
    aws_secret_access_key: str
    aws_session_token: str
    region_name: str
    endpoint_url: str
    config: "AioConfig"


@dataclass(slots=True)
class _ReasoningAccumulator:
    text: str | None = None
    signature: str | None = None
    redacted_content: bytes | None = None

    def add(self, delta: "ReasoningContentBlockDeltaTypeDef") -> None:
        if (text := delta.get("text")) is not None:
            self.text = (self.text or "") + text
        if (signature := delta.get("signature")) is not None:
            self.signature = (self.signature or "") + signature
        if (redacted := delta.get("redactedContent")) is not None:
            self.redacted_content = (self.redacted_content or b"") + redacted

    def to_block(self) -> "ReasoningContentBlockOutputTypeDef | None":
        if self.redacted_content is not None:
            return {"redactedContent": self.redacted_content}
        if self.text is None and self.signature is None:
            return None
        reasoning: ReasoningTextBlockTypeDef = {"text": self.text or ""}
        if self.signature is not None:
            reasoning["signature"] = self.signature
        return {"reasoningText": reasoning}


class BedrockClient(LLMClient):
    """Amazon Bedrock client for the Converse API (aiobotocore)."""

    def __init__(
        self,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | None = None,
        aws_session_token: str | None = None,
        profile_name: str | None = None,
        region_name: str | None = None,
        endpoint_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        botocore_config: BotocoreConfig | None = None,
        session: AioSession | None = None,
        create_options: CreateOptions | None = None,
    ) -> None:
        if create_options is None:
            raise TypeError("BedrockClient requires create_options with a model")
        self._session = session or AioSession(profile=profile_name)

        config = botocore_config
        if config is None:
            if timeout is not None:
                config = BotocoreConfig(connect_timeout=timeout, read_timeout=timeout)
            if max_retries is not None:
                retries_config = BotocoreConfig(retries={"max_attempts": max_retries, "mode": "standard"})
                config = config.merge(retries_config) if config is not None else retries_config

        self._client_kwargs: _ClientOptions = {}
        if aws_access_key_id is not None:
            self._client_kwargs["aws_access_key_id"] = aws_access_key_id
        if aws_secret_access_key is not None:
            self._client_kwargs["aws_secret_access_key"] = aws_secret_access_key
        if aws_session_token is not None:
            self._client_kwargs["aws_session_token"] = aws_session_token
        if region_name is not None:
            self._client_kwargs["region_name"] = region_name
        if endpoint_url is not None:
            self._client_kwargs["endpoint_url"] = endpoint_url
        if config is not None:
            # aiobotocore accepts botocore.Config at runtime, but its overloads only list AioConfig.
            self._client_kwargs["config"] = cast("AioConfig", config)

        self._create_options = create_options
        self._streaming = self._create_options.get("stream", False)
        self._model: str = self._create_options["model"]

    async def __call__(
        self,
        messages: Sequence[BaseEvent],
        context: "ConversationContext",
        *,
        tools: Iterable[ToolSchema],
        response_schema: ResponseProto[Any] | None,
        serializer: SerializerProto,
    ) -> ModelResponse:
        if response_schema and response_schema.system_prompt:
            prompt: Iterable[str] = chain(context.prompt, (response_schema.system_prompt,))
        else:
            prompt = context.prompt

        bedrock_messages = convert_messages(messages, serializer)
        tools_list = [tool_to_api(t) for t in tools]

        # The streaming request has the same fields, with an extra guardrail option.
        kwargs: ConverseStreamRequestTypeDef = {"modelId": self._model, "messages": bedrock_messages}

        system_text = "\n".join(prompt)
        if system_text:
            kwargs["system"] = [{"text": system_text}]

        inference_config: InferenceConfigurationTypeDef = {}
        if (max_tokens := self._create_options.get("max_tokens")) is not None:
            inference_config["maxTokens"] = max_tokens
        if (temperature := self._create_options.get("temperature")) is not None:
            inference_config["temperature"] = temperature
        if (top_p := self._create_options.get("top_p")) is not None:
            inference_config["topP"] = top_p
        if (stop_sequences := self._create_options.get("stop_sequences")) is not None:
            inference_config["stopSequences"] = stop_sequences
        if inference_config:
            kwargs["inferenceConfig"] = inference_config

        # Converse rejects an empty tools list
        if tools_list:
            kwargs["toolConfig"] = {"tools": tools_list}

        if output_config := response_proto_to_output_config(response_schema):
            kwargs["outputConfig"] = output_config

        if (request_fields := self._create_options.get("additional_model_request_fields")) is not None:
            kwargs["additionalModelRequestFields"] = dict(request_fields)
        if (response_paths := self._create_options.get("additional_model_response_field_paths")) is not None:
            kwargs["additionalModelResponseFieldPaths"] = response_paths
        if (guardrail := self._create_options.get("guardrail_config")) is not None:
            kwargs["guardrailConfig"] = guardrail
        if (performance := self._create_options.get("performance_config")) is not None:
            kwargs["performanceConfig"] = performance
        if (request_metadata := self._create_options.get("request_metadata")) is not None:
            kwargs["requestMetadata"] = request_metadata

        async with self._session.create_client("bedrock-runtime", **self._client_kwargs) as client:
            if self._streaming:
                stream_response = await client.converse_stream(**kwargs)
                return await self._process_stream(stream_response["stream"], context)

            return await self._process_completion(await client.converse(**kwargs), context)

    async def _process_completion(
        self,
        response: "ConverseResponseTypeDef",
        context: "ConversationContext",
    ) -> ModelResponse:
        output = response.get("output")
        message = output.get("message") if output is not None else None
        content_blocks = message["content"] if message is not None else []

        text_parts: list[str] = []
        calls: list[ToolCallEvent] = []
        reasoning_blocks: list[ReasoningContentBlockOutputTypeDef] = []
        for block in content_blocks:
            if reasoning := block.get("reasoningContent"):
                if (reasoning_text := reasoning.get("reasoningText")) and reasoning_text["text"]:
                    await context.send(ModelReasoning(reasoning_text["text"]))
                reasoning_blocks.append(reasoning)

            if text := block.get("text"):
                text_parts.append(text)

            if tool_use := block.get("toolUse"):
                calls.append(
                    ToolCallEvent(
                        id=tool_use["toolUseId"],
                        name=tool_use["name"],
                        arguments=json.dumps(tool_use.get("input") or {}),
                    )
                )

        if reasoning_blocks:
            await context.send(BedrockReasoningEvent(reasoning_blocks))

        model_msg: MultipartModelMessage | None = None
        if text_parts:
            model_msg = MultipartModelMessage(text_parts)
            # Keep the completed ModelMessage event for existing stream observers.
            await context.send(ModelMessage(model_msg.content))

        return ModelResponse(
            message=model_msg,
            tool_calls=ToolCallsEvent(calls),
            usage=normalize_usage(response.get("usage")),
            # Converse does not echo the model back — report the configured id
            model=self._model,
            provider="bedrock",
            finish_reason=response.get("stopReason"),
        )

    async def _process_stream(
        self,
        stream: AsyncIterable["ConverseStreamOutputTypeDef"],
        context: "ConversationContext",
    ) -> ModelResponse:
        full_content: str = ""
        usage = Usage()
        finish_reason: str | None = None
        calls: list[ToolCallEvent] = []

        # toolUse input arrives as partial JSON strings, accumulated by contentBlockIndex
        tool_accs: dict[int, dict[str, str]] = {}
        reasoning_accs: dict[int, _ReasoningAccumulator] = {}

        async for event in stream:
            if block_start := event.get("contentBlockStart"):
                if tool_start := block_start["start"].get("toolUse"):
                    tool_accs[block_start["contentBlockIndex"]] = {
                        "id": tool_start["toolUseId"],
                        "name": tool_start["name"],
                        "arguments": "",
                    }

            elif block_delta := event.get("contentBlockDelta"):
                delta = block_delta["delta"]
                if text := delta.get("text"):
                    full_content += text
                    await context.send(ModelMessageChunk(text))
                if reasoning := delta.get("reasoningContent"):
                    reasoning_accs.setdefault(block_delta["contentBlockIndex"], _ReasoningAccumulator()).add(reasoning)
                    if reasoning_text := reasoning.get("text"):
                        await context.send(ModelReasoning(reasoning_text))
                if (tool_delta := delta.get("toolUse")) and (
                    acc := tool_accs.get(block_delta["contentBlockIndex"])
                ) is not None:
                    acc["arguments"] += tool_delta["input"]

            elif block_stop := event.get("contentBlockStop"):
                if (acc := tool_accs.pop(block_stop["contentBlockIndex"], None)) is not None:
                    calls.append(ToolCallEvent(id=acc["id"], name=acc["name"], arguments=acc["arguments"] or "{}"))

            elif message_stop := event.get("messageStop"):
                finish_reason = message_stop.get("stopReason")

            elif metadata := event.get("metadata"):
                usage = normalize_usage(metadata.get("usage"))

        # Flush tool calls whose contentBlockStop never arrived.
        for acc in tool_accs.values():
            calls.append(ToolCallEvent(id=acc["id"], name=acc["name"], arguments=acc["arguments"] or "{}"))
        # Publish one replay event, ordered by index even if a stop event is missing.
        reasoning_blocks = [
            block for index in sorted(reasoning_accs) if (block := reasoning_accs[index].to_block()) is not None
        ]
        if reasoning_blocks:
            await context.send(BedrockReasoningEvent(reasoning_blocks))

        message: ModelMessage | None = None
        if full_content:
            message = ModelMessage(full_content)
            await context.send(message)

        return ModelResponse(
            message=message,
            tool_calls=ToolCallsEvent(calls),
            usage=usage,
            model=self._model,
            provider="bedrock",
            finish_reason=finish_reason,
        )
