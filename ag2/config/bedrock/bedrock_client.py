# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterable, Mapping, Sequence
from itertools import chain
from typing import TYPE_CHECKING, Any, Required, TypedDict, cast

from aiobotocore.session import AioSession
from botocore.config import Config as BotocoreConfig
from fast_depends.library.serializer import SerializerProto

from ag2.config.client import LLMClient
from ag2.context import ConversationContext
from ag2.events import BaseEvent, ModelMessage, ModelReasoning, ModelResponse
from ag2.response import ResponseProto
from ag2.tools.schemas import ToolSchema

from ._response import _StreamAssembler, _read_completion
from .events import BedrockReasoningResponse, _BedrockReplayGuard, _ConverseReplayScope
from .mappers import convert_messages, response_proto_to_output_config, tool_to_api

if TYPE_CHECKING:
    from aiobotocore.config import AioConfig
    from types_aiobotocore_bedrock_runtime.type_defs import (
        GuardrailConfigurationTypeDef,
        GuardrailStreamConfigurationTypeDef,
        InferenceConfigurationTypeDef,
        MessageUnionTypeDef,
        OutputConfigTypeDef,
        PerformanceConfigurationTypeDef,
        SystemContentBlockTypeDef,
        ToolConfigurationTypeDef,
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


class _ConverseOptions(TypedDict, total=False):
    """The request fields AG2 uses with the same type in both Converse operations."""

    modelId: Required[str]
    messages: Sequence["MessageUnionTypeDef"]
    system: Sequence["SystemContentBlockTypeDef"]
    inferenceConfig: "InferenceConfigurationTypeDef"
    toolConfig: "ToolConfigurationTypeDef"
    outputConfig: "OutputConfigTypeDef"
    additionalModelRequestFields: Mapping[str, Any]
    additionalModelResponseFieldPaths: Sequence[str]
    performanceConfig: "PerformanceConfigurationTypeDef"
    requestMetadata: Mapping[str, str]


class BedrockClient(LLMClient):
    """Amazon Bedrock client for the Converse API (aiobotocore).

    The request that produced a running reasoning tool round must be retained
    unchanged until its results are sent. This includes any status in that
    request; non-persistent status or compaction of the request prefix can
    prevent replay. If the wire prefix (including block order), prompt or
    tools change, the client stops locally rather than restoring the original
    request. A reasoning tool round with an unsupported content block is
    rejected; an answer without tool calls keeps its visible text without
    replaying incomplete native blocks.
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
        # Read the stored round only to validate it: request content always comes
        # from the policy-shaped messages, even when the policy removed the round.
        stored_events = list(await context.stream.history.get_events())
        bedrock_messages = convert_messages(
            messages, serializer, replay_scope=replay_scope, stored_events=stored_events
        )
        request_fingerprint = replay_scope.fingerprint(bedrock_messages)
        kwargs: _ConverseOptions = {"modelId": self._model, "messages": bedrock_messages}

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
        if (performance := self._create_options.get("performance_config")) is not None:
            kwargs["performanceConfig"] = cast("PerformanceConfigurationTypeDef", performance)
        if (request_metadata := self._create_options.get("request_metadata")) is not None:
            kwargs["requestMetadata"] = request_metadata
        guardrail = self._create_options.get("guardrail_config")

        async with self._session.create_client("bedrock-runtime", **self._client_kwargs) as client:
            if self._streaming:
                if guardrail is None:
                    stream_response = await client.converse_stream(**kwargs)
                else:
                    stream_response = await client.converse_stream(
                        **kwargs, guardrailConfig=cast("GuardrailStreamConfigurationTypeDef", guardrail)
                    )
                assembler = _StreamAssembler()
                async for event in stream_response["stream"]:
                    if (display := assembler.accept(event)) is not None:
                        await context.send(display)
                completed = assembler.finish()
            else:
                if guardrail is None:
                    completion = await client.converse(**kwargs)
                else:
                    completion = await client.converse(
                        **kwargs, guardrailConfig=cast("GuardrailConfigurationTypeDef", guardrail)
                    )
                completed = _read_completion(completion)

            response = completed.to_model_response(self._model, request_fingerprint)
            for reasoning in completed.reasoning_chunks:
                await context.send(ModelReasoning(reasoning))
            if response.message and response.message.content:
                # Keep the completed ModelMessage event for existing stream observers.
                await context.send(ModelMessage(response.message.content))

        if stored_events and isinstance(response, BedrockReasoningResponse) and response.tool_calls:
            # A middleware may replace the response before the agent stores it.
            # Keep only the obligation independently, never a hidden copy to send.
            guard = _BedrockReplayGuard([call.id for call in response.tool_calls.calls])
            await context.stream.history.append(guard, context)
        return response
