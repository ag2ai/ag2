# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
import logging
from collections.abc import AsyncIterable, Iterable, Sequence
from itertools import chain
from typing import Any, Literal, Required, TypedDict, cast

import httpx2
from anthropic import NOT_GIVEN, AsyncAnthropic, OpenTelemetryClientOption
from anthropic.types import (
    ContainerUploadBlock,
    ContentBlock,
    DiagnosticsParam,
    Message,
    MessageCreateParamsContainerParam,
    MessageParam,
    MetadataParam,
    OutputConfigParam,
    RawMessageDeltaEvent,
    RawMessageStreamEvent,
    RedactedThinkingBlock,
    ServerToolUseBlock,
    SkillParams,
    TextBlock,
    TextBlockParam,
    ThinkingBlock,
    ToolUnionParam,
    ToolUseBlock,
)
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
from ag2.tools.builtin.code_execution import CodeExecutionToolSchema
from ag2.tools.builtin.skills import SkillsToolSchema
from ag2.tools.schemas import ToolSchema

from .events import (
    AnthropicCacheDiagnostics,
    AnthropicContainerUploadEvent,
    AnthropicModelResponse,
    AnthropicRedactedThinkingEvent,
    AnthropicServerToolCallEvent,
    AnthropicServerToolResultBlockType,
    AnthropicServerToolResultEvent,
)
from .mappers import (
    convert_messages,
    decode_tool_input,
    extract_mcp_servers,
    extract_skills_for_container,
    inject_cache_breakpoint,
    is_assistant_block,
    normalize_assistant_block,
    normalize_usage,
    response_proto_to_output_config,
    serialize_assistant_blocks,
    tools_to_api,
)

logger = logging.getLogger(__name__)


def _tool_use_vendor_metadata(block: ToolUseBlock) -> dict[str, Any]:
    """Provider fields ``ToolCallEvent`` has no column for but must replay."""
    meta: dict[str, Any] = {}
    if block.caller is not None:
        meta["caller"] = block.caller.model_dump(mode="json")
    if block.toolset_name is not None:
        meta["toolset_name"] = block.toolset_name
    return meta


def _message_usage(message: Message) -> Usage:
    return normalize_usage(message.usage.model_dump() if message.usage else {})


def _apply_message_delta(message: Message, event: RawMessageDeltaEvent) -> None:
    delta = event.delta
    message.stop_reason = delta.stop_reason
    message.stop_sequence = delta.stop_sequence
    message.stop_details = delta.stop_details
    if delta.container is not None:
        message.container = delta.container

    # Delta counts are cumulative. Absent fields keep their message_start value.
    usage = event.usage
    message.usage.output_tokens = usage.output_tokens
    if usage.input_tokens is not None:
        message.usage.input_tokens = usage.input_tokens
    if usage.cache_creation_input_tokens is not None:
        message.usage.cache_creation_input_tokens = usage.cache_creation_input_tokens
    if usage.cache_read_input_tokens is not None:
        message.usage.cache_read_input_tokens = usage.cache_read_input_tokens
    if usage.server_tool_use is not None:
        message.usage.server_tool_use = usage.server_tool_use
    if usage.output_tokens_details is not None:
        message.usage.output_tokens_details = usage.output_tokens_details


async def _normalize_response(
    response: Message, calls: list[ToolCallEvent], context: ConversationContext
) -> AnthropicModelResponse:
    parts = [block.text for block in response.content if isinstance(block, TextBlock) and is_assistant_block(block)]
    message: ModelMessage | MultipartModelMessage | None = None
    if len(parts) > 1:
        message = MultipartModelMessage(parts)
    elif parts:
        message = ModelMessage(parts[0])
    if message is not None:
        await context.send(ModelMessage(message.content))
    return AnthropicModelResponse(
        message=message,
        tool_calls=ToolCallsEvent(calls),
        usage=_message_usage(response),
        model=response.model,
        provider="anthropic",
        finish_reason=response.stop_reason,
        response_id=response.id,
    )


Speed = Literal["standard", "fast"]


class CreateOptions(TypedDict, total=False):
    # `temperature`, `top_p` and `top_k` are absent on purpose: the Messages API
    # version `anthropic` 2.x sends no longer accepts them, and answers 400.
    model: str
    max_tokens: int
    stop_sequences: list[str] | None
    stream: bool
    metadata: dict[str, str] | None
    service_tier: str | None
    speed: Speed | None


class _MessageRequest(TypedDict, total=False):
    model: Required[str]
    max_tokens: Required[int]
    messages: Required[list[MessageParam]]
    system: str | list[TextBlockParam]
    stop_sequences: list[str]
    metadata: MetadataParam
    service_tier: Literal["auto", "standard_only"]
    speed: Speed
    output_config: OutputConfigParam
    tools: list[ToolUnionParam]
    container: MessageCreateParamsContainerParam
    diagnostics: DiagnosticsParam
    extra_headers: dict[str, str]
    extra_body: dict[str, object]


class AnthropicClient(LLMClient):
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int = 2,
        default_headers: dict[str, str] | None = None,
        http_client: httpx2.AsyncClient | None = None,
        create_options: CreateOptions | None = None,
        prompt_caching: bool = True,
        cache_diagnostics: bool = False,
        extra_body: dict[str, Any] | None = None,
        open_telemetry: OpenTelemetryClientOption = None,
    ) -> None:
        self._client = AsyncAnthropic(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout if timeout is not None else NOT_GIVEN,
            max_retries=max_retries,
            default_headers=default_headers,
            http_client=http_client,
            open_telemetry=open_telemetry,
        )

        self._create_options: CreateOptions = create_options.copy() if create_options is not None else {}
        self._streaming = self._create_options.get("stream", False)
        self._prompt_caching = prompt_caching
        self._cache_diagnostics = cache_diagnostics
        self._last_message_id: str | None = None

        self._extra_body = extra_body

        self._default_betas = _default_betas(default_headers)

    async def __call__(
        self,
        messages: Sequence[BaseEvent],
        context: "ConversationContext",
        *,
        tools: Iterable[ToolSchema],
        response_schema: ResponseProto[Any] | None,
        serializer: SerializerProto,
    ) -> ModelResponse:
        anthropic_messages = convert_messages(messages, serializer, allow_isolated_results=False)

        if response_schema and response_schema.system_prompt:
            prompt: Iterable[str] = chain(context.prompt, (response_schema.system_prompt,))
        else:
            prompt = context.prompt

        if self._prompt_caching and anthropic_messages:
            inject_cache_breakpoint(anthropic_messages)

        tools_schemas = list(tools)
        tools_without_skills = [t for t in tools_schemas if not isinstance(t, SkillsToolSchema)]
        anthropic_skills = extract_skills_for_container(tools_schemas)

        if anthropic_skills and not any(isinstance(t, CodeExecutionToolSchema) for t in tools_without_skills):
            tools_without_skills.append(CodeExecutionToolSchema())

        tools_list = tools_to_api(tools_without_skills)
        mcp_servers = extract_mcp_servers(tools_without_skills)

        options = self._create_options
        if "model" not in options or "max_tokens" not in options:
            raise ValueError("Anthropic requires model and max_tokens")
        create_kwargs: _MessageRequest = {
            "model": options["model"],
            "max_tokens": options["max_tokens"],
            "messages": anthropic_messages,
        }
        if context.prompt or (response_schema and response_schema.system_prompt):
            create_kwargs["system"] = self._build_system(prompt)
        if (stops := options.get("stop_sequences")) is not None:
            create_kwargs["stop_sequences"] = stops
        if (metadata := options.get("metadata")) is not None:
            create_kwargs["metadata"] = cast(MetadataParam, metadata)
        if (speed := options.get("speed")) is not None:
            create_kwargs["speed"] = speed
        if (service_tier := options.get("service_tier")) is not None:
            if service_tier == "auto":
                create_kwargs["service_tier"] = "auto"
            elif service_tier == "standard_only":
                create_kwargs["service_tier"] = "standard_only"
            else:
                raise ValueError(f"Unsupported Anthropic service tier: {service_tier!r}")
        if r := response_proto_to_output_config(response_schema):
            create_kwargs["output_config"] = cast(OutputConfigParam, r)
        if tools_list:
            # This mapper also emits provider beta tools not modeled by the SDK.
            create_kwargs["tools"] = cast(list[ToolUnionParam], tools_list)

        betas: set[str] = set()

        if mcp_servers:
            betas.add("mcp-client-2025-11-20")
            create_kwargs["extra_body"] = {"mcp_servers": mcp_servers}

        if anthropic_skills:
            create_kwargs["container"] = {"skills": cast(list[SkillParams], anthropic_skills)}
            # Skills require both the code-execution and the skills beta.
            betas.update(("code-execution-2025-08-25", "skills-2025-10-02"))

        if betas:
            # The `anthropic` SDK matches header names case-insensitively, so this
            # per-request header *replaces* a same-named default rather than being
            # sent alongside it. Fold in the betas the user set as defaults, or
            # asking for one of ours would silently drop theirs.
            create_kwargs["extra_headers"] = {"anthropic-beta": ",".join(sorted(betas | self._default_betas))}

        # User keys win over framework-set keys (e.g. mcp_servers) on collision.
        if self._extra_body:
            existing = create_kwargs.get("extra_body") or {}
            create_kwargs["extra_body"] = {**existing, **self._extra_body}

        remaining_continuations = 5
        continued = False
        continuation_usage = Usage()
        assistant_blocks: list[ContentBlock] = []

        while True:
            if self._cache_diagnostics:
                create_kwargs["diagnostics"] = {"previous_message_id": self._last_message_id}
            if self._streaming:
                # The SDK's higher-level stream parses partial tool JSON before
                # yielding it and aborts on malformed fragments. Decode only at block stop.
                async with await self._client.messages.create(**create_kwargs, stream=True) as stream:
                    result, response = await self._process_stream(stream, context)
            else:
                response = await self._client.messages.create(**create_kwargs)
            await self._report_cache_diagnostics(response, create_kwargs, context)
            pause_block_count = len(assistant_blocks)
            assistant_blocks.extend(
                block for raw in response.content if (block := normalize_assistant_block(raw)) is not None
            )

            if response.stop_reason != "pause_turn" or not remaining_continuations:
                break
            if not self._streaming:
                for raw_block in response.content:
                    if (block := normalize_assistant_block(raw_block)) is not None:
                        await self._emit_provider_observation(block, context)
            continuation_usage += _message_usage(response)
            if content := serialize_assistant_blocks(response.content):
                anthropic_messages.append({"role": "assistant", "content": content})
            create_kwargs["messages"] = anthropic_messages
            continued = True
            remaining_continuations -= 1

        if not self._streaming:
            result = await self._process_response(response, context)
        elif continued and result.message is None:
            # Close the final slice even when it has no text, so transports do
            # not treat a previous pause slice as the final streamed answer.
            await context.send(ModelMessage(""))

        if (
            continued
            or len(assistant_blocks) > 1
            or any(
                isinstance(
                    block,
                    (ThinkingBlock, RedactedThinkingBlock, ServerToolUseBlock, AnthropicServerToolResultBlockType),
                )
                for block in assistant_blocks
            )
        ):
            # The SDK's final stream snapshot already includes thinking text and signature.
            result.replay_blocks = assistant_blocks
            result.replay_pause_block_count = pause_block_count
            result.replay_text = result.content
        result.usage += continuation_usage
        return result

    async def _report_cache_diagnostics(
        self,
        message: Message,
        create_kwargs: _MessageRequest,
        context: "ConversationContext",
    ) -> None:
        """Report why `message` missed the cache, and chain the next call to it."""
        if not self._cache_diagnostics:
            return

        diagnostics = create_kwargs.get("diagnostics")
        compared_with = diagnostics.get("previous_message_id") if diagnostics is not None else None
        if event := AnthropicCacheDiagnostics.from_message(
            getattr(message, "diagnostics", None), previous_message_id=compared_with
        ):
            await context.send(event)

        # A message without an id leaves the previous one standing: a stale comparison
        # still names a real message, where `None` would silently stop diagnosing.
        if message.id:
            self._last_message_id = message.id

    async def _emit_provider_observation(self, block: ContentBlock, context: ConversationContext) -> bool:
        if isinstance(block, (ServerToolUseBlock, AnthropicServerToolResultBlockType)):
            await self._emit_builtin_tool_block(block, context)
        elif isinstance(block, RedactedThinkingBlock):
            await context.send(AnthropicRedactedThinkingEvent(block=block, observation_only=True))
        elif isinstance(block, ContainerUploadBlock):
            await context.send(AnthropicContainerUploadEvent(block=block))
        else:
            return False
        return True

    async def _emit_builtin_tool_block(
        self, block: ServerToolUseBlock | AnthropicServerToolResultBlockType, context: ConversationContext
    ) -> None:
        if isinstance(block, ServerToolUseBlock):
            if not isinstance(block.input, dict):
                block = block.model_copy(update={"input": {}})
            if call := AnthropicServerToolCallEvent.from_block(block, observation_only=True):
                await context.send(call)
        else:
            await context.send(AnthropicServerToolResultEvent.from_block(block, observation_only=True))

    def _build_system(self, prompt: Iterable[str]) -> str | list[TextBlockParam]:
        text = "\n".join(prompt)
        if self._prompt_caching:
            return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]
        return text

    async def _process_response(
        self,
        response: Message,
        context: "ConversationContext",
    ) -> AnthropicModelResponse:
        calls: list[ToolCallEvent] = []

        for raw_block in response.content:
            block = normalize_assistant_block(raw_block)
            if block is None:
                if not is_assistant_block(raw_block):
                    logger.warning("Dropping unhandled Anthropic content block type=%r", raw_block.type)
                continue
            if isinstance(block, ThinkingBlock):
                if block.thinking:
                    await context.send(ModelReasoning(block.thinking))

            elif isinstance(block, ToolUseBlock) and isinstance(raw_block, ToolUseBlock):
                calls.append(
                    ToolCallEvent(
                        id=block.id,
                        name=block.name,
                        arguments=json.dumps(getattr(raw_block, "input", None)),
                        vendor_metadata=_tool_use_vendor_metadata(block),
                    )
                )

            elif not isinstance(block, TextBlock) and not await self._emit_provider_observation(block, context):
                # Without this the next block type Anthropic adds disappears with
                # no event, no warning and no trace in history.
                logger.warning(
                    "Dropping unhandled Anthropic content block type=%r (%s)",
                    block.type,
                    type(block).__name__,
                )

        return await _normalize_response(response, calls, context)

    async def _process_stream(
        self, stream: AsyncIterable[RawMessageStreamEvent], context: ConversationContext
    ) -> tuple[AnthropicModelResponse, Message]:
        message: Message | None = None
        message_stopped = False
        calls: list[ToolCallEvent] = []
        active: dict[int, ContentBlock] = {}
        completed: dict[int, ContentBlock] = {}
        arguments: dict[int, list[str]] = {}

        async for event in stream:
            if event.type == "message_start":
                message = event.message
            elif event.type == "message_stop":
                message_stopped = True
            elif event.type == "message_delta" and message is not None:
                _apply_message_delta(message, event)
            elif event.type == "content_block_start":
                start = event.content_block
                if is_assistant_block(start):
                    active[event.index] = start
                else:
                    logger.warning("Dropping unhandled Anthropic content block type=%r", start.type)
            elif event.type == "content_block_delta":
                block = active.get(event.index)
                delta = event.delta
                if isinstance(block, TextBlock):
                    if delta.type == "text_delta" and isinstance(getattr(delta, "text", None), str):
                        block.text += delta.text
                        await context.send(ModelMessageChunk(delta.text))
                    elif delta.type == "citations_delta":
                        block.citations = [*(block.citations or []), delta.citation]
                elif isinstance(block, ThinkingBlock):
                    if (
                        delta.type == "thinking_delta"
                        and isinstance(getattr(delta, "thinking", None), str)
                        and isinstance(previous := getattr(block, "thinking", ""), str)
                    ):
                        block.thinking = previous + delta.thinking
                        await context.send(ModelReasoning(delta.thinking))
                    elif delta.type == "signature_delta":
                        block.signature = delta.signature
                elif (
                    isinstance(block, (ToolUseBlock, ServerToolUseBlock))
                    and delta.type == "input_json_delta"
                    and isinstance(fragment := getattr(delta, "partial_json", None), str)
                ):
                    arguments.setdefault(event.index, []).append(fragment)
            elif event.type == "content_block_stop" and (block := active.pop(event.index, None)) is not None:
                fragments = arguments.pop(event.index, [])
                raw = "".join(fragments)
                if isinstance(block, (ToolUseBlock, ServerToolUseBlock)) and fragments:
                    if (inputs := decode_tool_input(raw)) is not None:
                        block.input = inputs
                    elif isinstance(block, ServerToolUseBlock):
                        logger.warning("Invalid server_tool_use input for id=%s", getattr(block, "id", None))
                if (validated := normalize_assistant_block(block)) is None:
                    continue
                if isinstance(validated, ToolUseBlock):
                    calls.append(
                        ToolCallEvent(
                            id=validated.id,
                            name=validated.name,
                            arguments=raw if fragments else json.dumps(validated.input),
                            vendor_metadata=_tool_use_vendor_metadata(validated),
                        )
                    )
                else:
                    await self._emit_provider_observation(validated, context)
                completed[event.index] = validated

        if message is None or not message_stopped:
            raise httpx2.RemoteProtocolError("Anthropic SSE stream ended before message_stop")

        message.content.extend(completed[index] for index in sorted(completed))
        return await _normalize_response(message, calls, context), message


def _default_betas(default_headers: dict[str, str] | None) -> frozenset[str]:
    """The ``anthropic-beta`` values a caller set as client defaults.

    Matched case-insensitively, and last-one-wins between two spellings of the
    same name, because that is what the SDK's own header merge does with them.
    """
    if not default_headers:
        return frozenset()
    value = ""
    for name, header in default_headers.items():
        if name.lower() == "anthropic-beta":
            value = header
    return frozenset(part.strip() for part in value.split(",") if part.strip())
