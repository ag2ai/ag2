# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections import defaultdict
from collections.abc import AsyncIterable, Iterable, Mapping, Sequence
from itertools import chain
from typing import TYPE_CHECKING, Any, Required, TypedDict, cast

from aiobotocore.session import AioSession
from botocore.config import Config as BotocoreConfig
from fast_depends.library.serializer import SerializerProto

from ag2.config.client import LLMClient
from ag2.context import ConversationContext
from ag2.events import BaseEvent, ModelMessage, ModelResponse, Usage
from ag2.response import ResponseProto
from ag2.tools.schemas import ToolSchema

from .events import BedrockReasoningResponse, _BedrockReplayGuard, _ConverseReplayScope
from .mappers import (
    convert_messages,
    convert_response,
    convert_stream_delta,
    normalize_usage,
    response_proto_to_output_config,
    tool_to_api,
)

if TYPE_CHECKING:
    from aiobotocore.config import AioConfig
    from types_aiobotocore_bedrock_runtime.type_defs import (
        ContentBlockDeltaTypeDef,
        ContentBlockOutputTypeDef,
        ContentBlockStartTypeDef,
        ConverseStreamOutputTypeDef,
        GuardrailConfigurationTypeDef,
        GuardrailStreamConfigurationTypeDef,
        InferenceConfigurationTypeDef,
        MessageUnionTypeDef,
        OutputConfigTypeDef,
        PerformanceConfigurationTypeDef,
        ReasoningContentBlockDeltaTypeDef,
        ReasoningContentBlockOutputTypeDef,
        ReasoningTextBlockTypeDef,
        SystemContentBlockTypeDef,
        ToolConfigurationTypeDef,
        ToolUseBlockOutputTypeDef,
        ToolUseBlockStartTypeDef,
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
                response = await self._process_stream(stream_response["stream"], context, request_fingerprint)
            else:
                if guardrail is None:
                    completed = await client.converse(**kwargs)
                else:
                    completed = await client.converse(
                        **kwargs, guardrailConfig=cast("GuardrailConfigurationTypeDef", guardrail)
                    )
                message = (completed.get("output") or {}).get("message")
                response, observations = convert_response(
                    message["content"] if message is not None else [],
                    stop_reason=completed.get("stopReason"),
                    usage=normalize_usage(completed.get("usage")),
                    model=self._model,
                    request_fingerprint=request_fingerprint,
                )
                for observation in observations:
                    await context.send(observation)
            if response.message and response.message.content:
                # Keep the completed ModelMessage event for existing stream observers.
                await context.send(ModelMessage(response.message.content))

        if stored_events and isinstance(response, BedrockReasoningResponse) and response.tool_calls:
            # A middleware may replace the response before the agent stores it.
            # Keep only the obligation independently, never a hidden copy to send.
            guard = _BedrockReplayGuard([call.id for call in response.tool_calls.calls])
            await context.stream.history.append(guard, context)
        return response

    async def _process_stream(
        self,
        stream: AsyncIterable["ConverseStreamOutputTypeDef"],
        context: ConversationContext,
        request_fingerprint: str,
    ) -> ModelResponse:
        starts: dict[int, ContentBlockStartTypeDef] = {}
        deltas: defaultdict[int, list[ContentBlockDeltaTypeDef]] = defaultdict(list)
        closed: set[int] = set()
        message_started: bool | None = None  # None: missing; False: empty, duplicate or late
        stop_reason: str | None = None
        usage = Usage()
        async for frame in stream:
            delta = frame.get("contentBlockDelta")
            if "messageStart" in frame:
                message_started = (
                    message_started is None
                    and stop_reason is None
                    and not (starts or deltas or closed)
                    and bool(frame["messageStart"])
                )
            elif start := frame.get("contentBlockStart"):
                index = start["contentBlockIndex"]
                if stop_reason is not None or index in starts or index in deltas or index in closed:
                    raise ValueError("Invalid Bedrock ConverseStream response: unexpected contentBlockStart")
                starts[index] = start.get("start", {})
            elif update := delta or frame.get("contentBlockStop"):
                index = update["contentBlockIndex"]
                if stop_reason is not None or index in closed:
                    kind = "contentBlockDelta" if delta else "contentBlockStop"
                    raise ValueError(f"Invalid Bedrock ConverseStream response: unexpected {kind}")
                if delta:
                    fragment = delta.get("delta", {})
                    _validate_stream_delta(fragment, starts.get(index, {}))
                    deltas[index].append(fragment)
                    if display := convert_stream_delta(fragment):
                        await context.send(display)
                else:
                    closed.add(index)
            elif stop := frame.get("messageStop"):
                if stop_reason is not None:
                    raise ValueError("Invalid Bedrock ConverseStream response: duplicate messageStop")
                if not (closed.issuperset(starts) and closed.issuperset(deltas)):
                    raise ValueError("Incomplete Bedrock ConverseStream response: missing contentBlockStop")
                stop_reason = stop["stopReason"]
            elif metadata := frame.get("metadata"):
                usage = normalize_usage(metadata.get("usage"))

        if stop_reason is None:
            raise ValueError("Incomplete Bedrock ConverseStream response: missing messageStop")
        blocks, arguments, kinds = _assemble_stream_blocks(starts, deltas, closed, message_started)
        result, _ = convert_response(
            blocks,
            stop_reason=stop_reason,
            usage=usage,
            model=self._model,
            request_fingerprint=request_fingerprint,
            stream_arguments=arguments,
            content_kinds=kinds,
            blocks_complete=len(blocks) == len(closed),
        )
        return result


def _validate_stream_delta(delta: "ContentBlockDeltaTypeDef", start: "ContentBlockStartTypeDef") -> None:
    if delta.get("text") is not None:
        return
    if "reasoningContent" in delta:
        if not set(delta["reasoningContent"]) <= {"text", "signature", "redactedContent"}:
            raise ValueError("Unsupported Bedrock reasoning delta")
    elif "toolUse" in delta:
        if start.get("toolUse") is None:
            raise ValueError("Incomplete Bedrock ConverseStream response: missing toolUse start")
        if delta["toolUse"].get("input") is None:
            raise ValueError("Incomplete Bedrock ConverseStream response: missing toolUse input")


def _assemble_stream_blocks(
    starts: Mapping[int, "ContentBlockStartTypeDef"],
    deltas: Mapping[int, Sequence["ContentBlockDeltaTypeDef"]],
    closed: set[int],
    message_started: bool | None,
) -> tuple[list["ContentBlockOutputTypeDef"], dict[int, str], set[str]]:
    has_calls = any(start.get("toolUse") is not None for start in starts.values())
    if has_calls:
        # Text-only streams need not have a well-formed start, but tool rounds do.
        if message_started is None:
            raise ValueError("Incomplete Bedrock ConverseStream response: missing messageStart before content")
        if not message_started:
            raise ValueError("Invalid Bedrock ConverseStream response: empty, duplicate or late messageStart")

    blocks: list[ContentBlockOutputTypeDef] = []
    arguments: dict[int, str] = {}
    kinds: set[str] = set()
    missing_blocks = False
    for expected, index in enumerate(sorted(closed)):
        start = starts.get(index, {})
        fragments = deltas.get(index, ())
        # Include unknown SDK variants: replay cannot silently omit part of a reasoning turn.
        block_kinds = set(start) | {kind for fragment in fragments for kind in fragment}
        if len(block_kinds) > 1 and ("toolUse" in block_kinds or {"text", "reasoningContent"} <= block_kinds):
            raise ValueError("Invalid Bedrock ConverseStream response: mixed content block kinds")
        # A gap or a block without a kind can hide a missing reasoning block.
        missing_blocks |= index != expected or not block_kinds
        kinds.update(block_kinds)
        if (tool_start := start.get("toolUse")) is not None:
            raw = "".join(fragment["toolUse"]["input"] for fragment in fragments if "toolUse" in fragment) or "{}"
            arguments[len(blocks)] = raw
            blocks.append({"toolUse": _stream_tool_use(tool_start, raw)})
        elif text := [part for fragment in fragments if (part := fragment.get("text")) is not None]:
            blocks.append({"text": "".join(text)})
        elif "reasoningContent" in block_kinds:
            reasoning = _stream_reasoning([
                fragment["reasoningContent"] for fragment in fragments if "reasoningContent" in fragment
            ])
            if reasoning is not None:
                blocks.append({"reasoningContent": reasoning})

    if ("reasoningContent" in kinds or has_calls) and missing_blocks:
        raise ValueError("Incomplete Bedrock ConverseStream response: missing content block")
    return blocks, arguments, kinds


def _stream_tool_use(start: "ToolUseBlockStartTypeDef", arguments: str) -> "ToolUseBlockOutputTypeDef":
    try:
        tool_input = json.loads(arguments)
    except ValueError as exc:
        raise ValueError("Invalid Bedrock ConverseStream tool input: expected JSON") from exc
    if not isinstance(tool_input, dict):
        raise ValueError("Invalid Bedrock ConverseStream tool input: expected a JSON object")
    block: ToolUseBlockOutputTypeDef = {"toolUseId": start["toolUseId"], "name": start["name"], "input": tool_input}
    if (tool_use_type := start.get("type")) is not None:
        block["type"] = tool_use_type
    return block


def _stream_reasoning(
    fragments: Sequence["ReasoningContentBlockDeltaTypeDef"],
) -> "ReasoningContentBlockOutputTypeDef | None":
    text = [value for part in fragments if (value := part.get("text")) is not None]
    signatures = [value for part in fragments if (value := part.get("signature")) is not None]
    redacted = [ciphertext for part in fragments if (ciphertext := part.get("redactedContent")) is not None]
    if redacted:
        if text or signatures:
            raise ValueError("Invalid Bedrock reasoning block: mixed redacted content and reasoning text")
        return {"redactedContent": b"".join(redacted)}
    if not (text or signatures):
        return None
    reasoning: ReasoningTextBlockTypeDef = {"text": "".join(text)}
    if signatures:
        reasoning["signature"] = "".join(signatures)
    return {"reasoningText": reasoning}
