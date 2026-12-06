# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
import logging
from collections.abc import AsyncIterator, Iterable, Sequence
from itertools import chain
from typing import Any, Literal, Required, TypedDict, cast

import httpx2
from anthropic import NOT_GIVEN, AsyncAnthropic, AsyncMessageStream, OpenTelemetryClientOption
from anthropic.lib.streaming import ParsedMessageStreamEvent
from anthropic.types import (
    ContainerUploadBlock,
    ContentBlock,
    DiagnosticsParam,
    Message,
    MessageCreateParamsContainerParam,
    MessageParam,
    MetadataParam,
    OutputConfigParam,
    RedactedThinkingBlock,
    ServerToolUseBlock,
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
    ToolResultEvent,
    ToolResultsEvent,
    Usage,
    is_conversational,
)
from ag2.response import ResponseProto
from ag2.tools.builtin.code_execution import CodeExecutionToolSchema
from ag2.tools.builtin.skills import SkillsToolSchema
from ag2.tools.schemas import ToolSchema

from .events import (
    AnthropicCacheDiagnostics,
    AnthropicContainerUploadEvent,
    AnthropicModelResponse,
    AnthropicRedactedThinkingObservation,
    AnthropicServerToolCallObservation,
    AnthropicServerToolResultBlockType,
    AnthropicServerToolResultObservation,
    decode_tool_input,
)
from .mappers import (
    convert_messages,
    extract_mcp_servers,
    extract_skills_for_container,
    has_orphaned_handoff,
    inject_cache_breakpoint,
    is_assistant_block,
    is_mcp_toolset,
    lost_results_before_drain,
    normalize_assistant_block,
    normalize_usage,
    response_proto_to_output_config,
    serialize_assistant_blocks,
    tools_to_api,
    trailing_drained_request,
)

logger = logging.getLogger(__name__)


def _tool_call(block: ToolUseBlock, arguments: str) -> ToolCallEvent:
    metadata: dict[str, Any] = {}
    if block.caller is not None:
        metadata["caller"] = block.caller.model_dump(mode="json")
    if block.toolset_name is not None:
        metadata["toolset_name"] = block.toolset_name
    return ToolCallEvent(id=block.id, name=block.name, arguments=arguments, vendor_metadata=metadata)


def _message_usage(message: Message) -> Usage:
    return normalize_usage(message.usage.model_dump() if message.usage else {})


async def _normalize_response(
    response: Message,
    blocks: Iterable[ContentBlock | None],
    calls: list[ToolCallEvent],
    context: ConversationContext,
) -> AnthropicModelResponse:
    parts = [block.text for block in blocks if isinstance(block, TextBlock)]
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
    metadata: MetadataParam | dict[str, str] | None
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
        # An empty string is the same as "not provided": the SDK only falls
        # back to the environment variable when api_key is None.
        api_key = api_key or None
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
        if has_orphaned_handoff(messages):
            raise ValueError(
                "Cannot resume Anthropic client tools without the original assistant response in the assembled history"
            )
        if (drain := trailing_drained_request(messages)) is not None and lost_results_before_drain(
            messages, drain, await context.stream.history.get_events()
        ):
            raise ValueError("Cannot send queued Anthropic input without the tool results from the active round")
        anthropic_messages = convert_messages(messages, serializer, allow_isolated_results=False)
        if not anthropic_messages and any(
            isinstance(event, (ToolResultEvent, ToolResultsEvent)) and is_conversational(event) for event in messages
        ):
            raise ValueError("Cannot send Anthropic tool results without a replayable conversation")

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
            # Keep accepting legacy dictionaries; the SDK passes them through on the wire.
            create_kwargs["metadata"] = cast(MetadataParam, metadata)
        if (speed := options.get("speed")) is not None:
            create_kwargs["speed"] = speed
        # Only pass SDK-supported values here; extra_body can override the tier below.
        service_tier = options.get("service_tier")
        if service_tier == "auto":
            create_kwargs["service_tier"] = "auto"
        elif service_tier == "standard_only":
            create_kwargs["service_tier"] = "standard_only"
        if output_config := response_proto_to_output_config(response_schema):
            create_kwargs["output_config"] = output_config
        betas: set[str] = set()
        if mcp_servers:
            # The stable Messages signature does not take the SDK's beta toolset param.
            betas.add("mcp-client-2025-11-20")
            create_kwargs["extra_body"] = {"mcp_servers": mcp_servers, "tools": tools_list}
        elif tools_list:
            create_kwargs["tools"] = [tool for tool in tools_list if not is_mcp_toolset(tool)]

        if anthropic_skills:
            create_kwargs["container"] = {"skills": anthropic_skills}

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
                async with self._client.messages.stream(**create_kwargs) as stream:
                    result, response, blocks = await self._process_stream(stream, context)
            else:
                response = await self._client.messages.create(**create_kwargs)
                normalized = [_accepted_block(raw) for raw in response.content]
                blocks = [block for block in normalized if block is not None]
            await self._report_cache_diagnostics(response, create_kwargs, context)
            pause_block_count = len(assistant_blocks)
            assistant_blocks.extend(blocks)

            if response.stop_reason != "pause_turn" or not remaining_continuations:
                if not self._streaming:
                    result = await self._process_response(response, context, blocks=normalized)
                break
            if not self._streaming:
                for block in blocks:
                    await self._emit_provider_observation(block, context)
            continuation_usage += _message_usage(response)
            if content := serialize_assistant_blocks(blocks):
                anthropic_messages.append({"role": "assistant", "content": content})
            create_kwargs["messages"] = anthropic_messages
            continued = True
            remaining_continuations -= 1

        if self._streaming and continued and result.message is None:
            # Close the final slice even when it has no text, so transports do
            # not treat a previous pause slice as the final streamed answer.
            await context.send(ModelMessage(""))

        if (
            continued
            or len(assistant_blocks) > 1
            or any(
                (isinstance(block, TextBlock) and bool(block.citations))
                or isinstance(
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
        if isinstance(block, ServerToolUseBlock):
            if call := AnthropicServerToolCallObservation.from_block(block, observation_only=True):
                await context.send(call)
        elif isinstance(block, AnthropicServerToolResultBlockType):
            await context.send(AnthropicServerToolResultObservation.from_block(block, observation_only=True))
        elif isinstance(block, RedactedThinkingBlock):
            await context.send(AnthropicRedactedThinkingObservation(block=block))
        elif isinstance(block, ContainerUploadBlock):
            await context.send(AnthropicContainerUploadEvent(block=block))
        else:
            return False
        return True

    def _build_system(self, prompt: Iterable[str]) -> str | list[TextBlockParam]:
        text = "\n".join(prompt)
        if self._prompt_caching:
            return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]
        return text

    async def _process_response(
        self,
        response: Message,
        context: "ConversationContext",
        *,
        blocks: list[ContentBlock | None],
    ) -> AnthropicModelResponse:
        calls: list[ToolCallEvent] = []
        for raw_block, block in zip(response.content, blocks, strict=True):
            if block is None:
                continue
            if isinstance(block, ThinkingBlock):
                if block.thinking:
                    await context.send(ModelReasoning(block.thinking))

            elif isinstance(block, ToolUseBlock) and isinstance(raw_block, ToolUseBlock):
                calls.append(_tool_call(block, json.dumps(getattr(raw_block, "input", None))))

            elif not isinstance(block, TextBlock) and not await self._emit_provider_observation(block, context):
                # Without this the next block type Anthropic adds disappears with
                # no event, no warning and no trace in history.
                logger.warning(
                    "Dropping unhandled Anthropic content block type=%r (%s)",
                    block.type,
                    type(block).__name__,
                )

        return await _normalize_response(response, blocks, calls, context)

    async def _process_stream(
        self, stream: AsyncMessageStream[None], context: ConversationContext
    ) -> tuple[AnthropicModelResponse, Message, list[ContentBlock]]:
        # The SDK owns the stream snapshot. Keep only the blocks validated for
        # AG2 history and the exact tool arguments, not the SDK's partial JSON.
        blocks: list[ContentBlock] = []
        calls: list[ToolCallEvent] = []
        arguments: list[str] = []
        initial_tool_input: dict[str, object] = {}
        block_open = False
        block_index = 0
        message: Message | None = None

        async for event in _checked_stream_events(stream):
            if event.type == "message_start":
                if event.message.content:
                    raise httpx2.RemoteProtocolError("Invalid Anthropic SSE message_start")
            elif event.type == "content_block_delta":
                if not block_open or event.index != block_index:
                    raise httpx2.RemoteProtocolError("Invalid Anthropic SSE delta block index")
            elif event.type == "text" and isinstance(event.text, str):
                await context.send(ModelMessageChunk(event.text))
            elif event.type == "thinking" and isinstance(event.thinking, str):
                await context.send(ModelReasoning(event.thinking))
            elif event.type == "input_json":
                arguments.append(event.partial_json)
            elif event.type == "content_block_start":
                if block_open:
                    raise httpx2.RemoteProtocolError("Anthropic SSE started a block before the previous block closed")
                if event.index != block_index:
                    raise httpx2.RemoteProtocolError("Invalid Anthropic SSE start block index")
                block_open = True
                start = event.content_block
                initial_tool_input = (
                    start.input
                    if isinstance(start, (ToolUseBlock, ServerToolUseBlock)) and isinstance(start.input, dict)
                    else {}
                )
                if isinstance(start, TextBlock) and is_assistant_block(start) and start.text:
                    await context.send(ModelMessageChunk(start.text))
            elif event.type == "content_block_stop":
                if not block_open or event.index != block_index:
                    raise httpx2.RemoteProtocolError("Invalid Anthropic SSE stop block index")
                block_open = False
                block_index += 1
                block = event.content_block
                raw = "".join(arguments)
                if isinstance(block, ToolUseBlock) and not arguments:
                    raw = json.dumps(getattr(block, "input", None))
                elif (
                    isinstance(block, (ToolUseBlock, ServerToolUseBlock))
                    and arguments
                    and decode_tool_input(raw) is None
                ):
                    # Validate completeness, but retain the SDK's parsed input for
                    # valid objects. Its partial parse alone cannot detect truncation.
                    if isinstance(block, ServerToolUseBlock):
                        logger.warning("Invalid server_tool_use input for id=%s", getattr(block, "id", None))
                    block = block.model_copy(update={"input": initial_tool_input})
                arguments.clear()
                if (validated := _accepted_block(block)) is None:
                    continue
                if isinstance(validated, ToolUseBlock):
                    calls.append(_tool_call(validated, raw))
                else:
                    await self._emit_provider_observation(validated, context)
                blocks.append(validated)
            elif event.type == "message_stop":
                if block_open:
                    raise httpx2.RemoteProtocolError("Anthropic SSE message_stop before all blocks closed")
                message = event.message

        if message is None:
            raise httpx2.RemoteProtocolError("Anthropic SSE stream ended before message_stop")
        result = await _normalize_response(message, blocks, calls, context)
        return result, message, blocks


async def _checked_stream_events(stream: AsyncMessageStream[None]) -> "AsyncIterator[ParsedMessageStreamEvent[None]]":
    # The SDK can index its snapshot before yielding a malformed delta/stop to
    # AG2. Translate the SDK error here, not errors from stream observers.
    try:
        async for event in stream:
            yield event
    except IndexError as exc:
        raise httpx2.RemoteProtocolError("Invalid Anthropic SSE block index") from exc


def _accepted_block(block: ContentBlock) -> ContentBlock | None:
    # The permissive SDK parser can append None for a missing citation delta.
    if isinstance(block, TextBlock) and (citations := block.citations) and any(c is None for c in citations):
        block = block.model_copy(update={"citations": [c for c in citations if c is not None]})
    accepted = normalize_assistant_block(block)
    if accepted is None:
        logger.warning("Dropping unhandled or malformed Anthropic content block type=%r", block.type)
    return accepted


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
