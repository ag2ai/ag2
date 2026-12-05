# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import AsyncIterable, Iterable, Sequence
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

from .events import BedrockReasoningResponse, _ConverseReplayScope
from .mappers import convert_messages, normalize_usage, response_proto_to_output_config, tool_to_api

if TYPE_CHECKING:
    from aiobotocore.config import AioConfig
    from types_aiobotocore_bedrock_runtime.type_defs import (
        ContentBlockTypeDef,
        ConverseRequestTypeDef,
        ConverseResponseTypeDef,
        ConverseStreamOutputTypeDef,
        ConverseStreamRequestTypeDef,
        GuardrailConfigurationTypeDef,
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
    additional_model_request_fields: dict[str, Any]
    additional_model_response_field_paths: list[str]
    guardrail_config: dict[str, Any]
    performance_config: dict[str, Any]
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
    """Amazon Bedrock client for the Converse API (aiobotocore).

    History policies must leave the request that produced a running reasoning
    tool round unchanged until its results are sent. If the prefix, prompt or
    tools change, the client stops locally rather than undoing policy changes.
    """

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
        if config is None and (timeout is not None or max_retries is not None):
            config_kwargs: dict[str, Any] = {}
            if timeout is not None:
                config_kwargs["connect_timeout"] = timeout
                config_kwargs["read_timeout"] = timeout
            if max_retries is not None:
                config_kwargs["retries"] = {"max_attempts": max_retries, "mode": "standard"}
            config = BotocoreConfig(**config_kwargs)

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

        tools_list = [tool_to_api(t) for t in tools]
        system_text = "\n".join(prompt)
        replay_scope = _ConverseReplayScope(self._model, system_text, tools_list)
        bedrock_messages = convert_messages(messages, serializer, replay_scope=replay_scope)
        request_fingerprint = replay_scope.fingerprint(bedrock_messages)
        kwargs: ConverseRequestTypeDef = {"modelId": self._model, "messages": bedrock_messages}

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
        guardrail = self._create_options.get("guardrail_config")
        if not self._streaming and guardrail is not None:
            kwargs["guardrailConfig"] = cast("GuardrailConfigurationTypeDef", guardrail)
        if (performance := self._create_options.get("performance_config")) is not None:
            kwargs["performanceConfig"] = cast("PerformanceConfigurationTypeDef", performance)
        if (request_metadata := self._create_options.get("request_metadata")) is not None:
            kwargs["requestMetadata"] = request_metadata

        async with self._session.create_client("bedrock-runtime", **self._client_kwargs) as client:
            if self._streaming:
                stream_kwargs = cast("ConverseStreamRequestTypeDef", kwargs)
                if guardrail is not None:
                    stream_kwargs["guardrailConfig"] = cast("GuardrailStreamConfigurationTypeDef", guardrail)
                stream_response = await client.converse_stream(**stream_kwargs)
                return await self._process_stream(stream_response["stream"], context, request_fingerprint)

            return await self._process_completion(await client.converse(**kwargs), context, request_fingerprint)

    async def _process_completion(
        self,
        response: "ConverseResponseTypeDef",
        context: "ConversationContext",
        request_fingerprint: str,
    ) -> ModelResponse:
        output = response.get("output")
        message = output.get("message") if output is not None else None
        content_blocks = message["content"] if message is not None else []

        text_parts: list[str] = []
        calls: list[ToolCallEvent] = []
        has_reasoning = False
        for block in content_blocks:
            if reasoning := block.get("reasoningContent"):
                if (reasoning_text := reasoning.get("reasoningText")) and reasoning_text["text"]:
                    await context.send(ModelReasoning(reasoning_text["text"]))
                has_reasoning = True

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

        model_msg: MultipartModelMessage | None = None
        if text_parts:
            model_msg = MultipartModelMessage(text_parts)
            # Keep the completed ModelMessage event for existing stream observers.
            await context.send(ModelMessage(model_msg.content))

        response_type = BedrockReasoningResponse if has_reasoning else ModelResponse
        result = response_type(
            message=model_msg,
            tool_calls=ToolCallsEvent(calls),
            usage=normalize_usage(response.get("usage")),
            # Converse does not echo the model back — report the configured id
            model=self._model,
            provider="bedrock",
            finish_reason=response.get("stopReason"),
        )
        if isinstance(result, BedrockReasoningResponse):
            result.replay_blocks = list(content_blocks)
            result.request_fingerprint = request_fingerprint
        return result

    async def _process_stream(
        self,
        stream: AsyncIterable["ConverseStreamOutputTypeDef"],
        context: "ConversationContext",
        request_fingerprint: str,
    ) -> ModelResponse:
        full_content: str = ""
        usage = Usage()
        finish_reason: str | None = None
        # Converse streams deltas for text, tool input and reasoning independently.
        tool_accs: dict[int, dict[str, str]] = {}
        reasoning_accs: dict[int, _ReasoningAccumulator] = {}
        text_accs: dict[int, str] = {}

        async for event in stream:
            if block_start := event.get("contentBlockStart"):
                if tool_start := block_start["start"].get("toolUse"):
                    tool_accs[block_start["contentBlockIndex"]] = {
                        "id": tool_start["toolUseId"],
                        "name": tool_start["name"],
                        "arguments": "",
                    }

            elif block_delta := event.get("contentBlockDelta"):
                index = block_delta["contentBlockIndex"]
                delta = block_delta["delta"]
                if (text := delta.get("text")) is not None:
                    text_accs[index] = text_accs.get(index, "") + text
                    if text:
                        full_content += text
                        await context.send(ModelMessageChunk(text))
                if reasoning := delta.get("reasoningContent"):
                    if index not in reasoning_accs:
                        reasoning_accs[index] = _ReasoningAccumulator()
                    reasoning_accs[index].add(reasoning)
                    if reasoning_text := reasoning.get("text"):
                        await context.send(ModelReasoning(reasoning_text))
                if (tool_delta := delta.get("toolUse")) and (acc := tool_accs.get(index)) is not None:
                    acc["arguments"] += tool_delta["input"]

            elif message_stop := event.get("messageStop"):
                finish_reason = message_stop.get("stopReason")

            elif metadata := event.get("metadata"):
                usage = normalize_usage(metadata.get("usage"))

        calls = {
            index: ToolCallEvent(id=acc["id"], name=acc["name"], arguments=acc["arguments"] or "{}")
            for index, acc in sorted(tool_accs.items())
        }
        reasoning_blocks = {
            index: block for index, acc in reasoning_accs.items() if (block := acc.to_block()) is not None
        }
        message: ModelMessage | None = None
        if full_content:
            message = ModelMessage(full_content)
            await context.send(message)

        response_type = BedrockReasoningResponse if reasoning_blocks else ModelResponse
        result = response_type(
            message=message,
            tool_calls=ToolCallsEvent(list(calls.values())),
            usage=usage,
            model=self._model,
            provider="bedrock",
            finish_reason=finish_reason,
        )
        if isinstance(result, BedrockReasoningResponse):
            result.request_fingerprint = request_fingerprint
            if finish_reason is not None:
                blocks = _stream_replay_blocks(reasoning_blocks, text_accs, calls)
                result.replay_blocks = list(blocks) if blocks is not None else None
        return result


def _stream_replay_blocks(
    reasoning: "dict[int, ReasoningContentBlockOutputTypeDef]",
    text: dict[int, str],
    calls: dict[int, ToolCallEvent],
) -> "list[ContentBlockTypeDef] | None":
    blocks: list[ContentBlockTypeDef] = []
    for index in sorted(reasoning.keys() | text.keys() | calls.keys()):
        if index in reasoning:
            blocks.append({"reasoningContent": reasoning[index]})
        elif index in text:
            blocks.append({"text": text[index]})
        else:
            call = calls[index]
            try:
                tool_input = json.loads(call.arguments)
            except json.JSONDecodeError:
                # Preserve the raw call for the tool executor, but never replay malformed JSON.
                return None
            blocks.append({"toolUse": {"toolUseId": call.id, "name": call.name, "input": tool_input}})
    return blocks
