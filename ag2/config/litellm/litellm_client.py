# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterable, Sequence
from itertools import chain
from typing import Any, Literal, Required, TypedDict

import litellm
from fast_depends.library.serializer import SerializerProto
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.types.utils import ChatCompletionDeltaToolCall, ChatCompletionMessageToolCall
from litellm.types.utils import ModelResponse as LiteLLMResponse
from litellm.types.utils import Usage as LiteLLMUsage

from ag2.config.client import LLMClient
from ag2.config.openai.mappers import convert_messages, response_proto_to_schema, tool_to_api
from ag2.context import ConversationContext
from ag2.events import (
    BaseEvent,
    ModelMessage,
    ModelMessageChunk,
    ModelReasoning,
    ModelResponse,
    ToolCallEvent,
    ToolCallsEvent,
    Usage,
)
from ag2.exceptions import UnsupportedToolError
from ag2.response import ResponseProto
from ag2.tools.schemas import ToolSchema

from .mappers import normalize_usage

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high"]
ToolChoice = Literal["none", "auto", "required"] | dict[str, Any]


class CreateOptions(TypedDict, total=False):
    """Keyword arguments for ``litellm.acompletion``, which takes credentials and generation params in one call."""

    model: Required[str]
    api_key: str | None
    base_url: str | None
    api_version: str | None
    timeout: float | None
    num_retries: int | None
    temperature: float | None
    top_p: float | None
    max_tokens: int | None
    frequency_penalty: float | None
    presence_penalty: float | None
    seed: int | None
    stop: str | list[str] | None
    tool_choice: ToolChoice | None
    parallel_tool_calls: bool | None
    reasoning_effort: ReasoningEffort | None
    metadata: dict[str, Any] | None
    drop_params: bool
    extra_headers: dict[str, str] | None
    extra_body: dict[str, Any] | None
    stream: bool
    stream_options: dict[str, bool] | None


class LiteLLMClient(LLMClient):
    def __init__(self, create_options: CreateOptions | None = None) -> None:
        # Left as ``None`` rather than widened to an empty mapping: ``model`` is
        # required, so there is no such thing as an empty set of create options.
        # Unset values stay out of the call, so LiteLLM and the provider apply their own defaults.
        self._create_options: dict[str, Any] | None = (
            None if create_options is None else {k: v for k, v in create_options.items() if v is not None}
        )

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

        if self._create_options is None:
            raise ValueError("LiteLLMClient was built without create options, so it has no model to call.")

        response_format = response_proto_to_schema(response_schema)

        # LiteLLM translates the OpenAI Chat Completions shape to each provider's own API,
        # so the Chat Completions mappers build the request.
        response = await litellm.acompletion(
            **self._create_options,
            messages=convert_messages(prompt, messages, serializer),
            tools=[tool_to_api(t) for t in tools] or None,
            response_format=dict(response_format) if response_format else None,
        )

        if isinstance(response, CustomStreamWrapper):
            return await self._process_stream(response, context)
        return await self._process_completion(response, context)

    async def _process_completion(
        self,
        completion: LiteLLMResponse,
        context: "ConversationContext",
    ) -> ModelResponse:
        model_msg: ModelMessage | None = None
        calls: list[ToolCallEvent] = []
        finish_reason: str | None = None

        # A completion can arrive with no choices: a content filter answers that way.
        # The turn still spent tokens and still has to come back as a response.
        if completion.choices:
            choice = completion.choices[0]
            msg = choice.message
            finish_reason = choice.finish_reason

            # LiteLLM deletes the attribute, not just leaves it None, when there is no reasoning.
            if reasoning := getattr(msg, "reasoning_content", None):
                await context.send(ModelReasoning(reasoning))

            if msg.content:
                model_msg = ModelMessage(msg.content)
                await context.send(model_msg)

            for call in msg.tool_calls or ():
                if not isinstance(call, ChatCompletionMessageToolCall) or call.function.name is None:
                    # ag2 sends function tools only, so there is nothing else to call back.
                    raise UnsupportedToolError(call.type, "litellm")
                calls.append(
                    ToolCallEvent(
                        id=call.id,
                        name=call.function.name,
                        arguments=call.function.arguments,
                    )
                )

        usage = getattr(completion, "usage", None)
        return ModelResponse(
            message=model_msg,
            tool_calls=ToolCallsEvent(calls),
            usage=normalize_usage(usage) if isinstance(usage, LiteLLMUsage) else Usage(),
            model=completion.model,
            provider="litellm",
            finish_reason=finish_reason,
            response_id=completion.id,
        )

    async def _process_stream(
        self,
        response_stream: CustomStreamWrapper,
        context: "ConversationContext",
    ) -> ModelResponse:
        full_content = ""
        usage = Usage()
        finish_reason: str | None = None
        resolved_model: str | None = None
        response_id: str | None = None

        # Accumulate tool calls by index (streaming sends partial updates per index)
        full_tool_calls: list[dict[str, str]] = []

        async for chunk in response_stream:
            # Usage arrives on the last chunk, because the client asks for `include_usage`
            if isinstance(chunk_usage := getattr(chunk, "usage", None), LiteLLMUsage):
                usage = normalize_usage(chunk_usage)

            if chunk.model:
                resolved_model = chunk.model

            response_id = chunk.id

            for choice in chunk.choices:
                if choice.finish_reason:
                    finish_reason = choice.finish_reason
                delta = choice.delta

                if reasoning := getattr(delta, "reasoning_content", None):
                    await context.send(ModelReasoning(reasoning))

                if delta.content:
                    full_content += delta.content
                    await context.send(ModelMessageChunk(delta.content))

                for tc in delta.tool_calls or []:
                    if not isinstance(tc, ChatCompletionDeltaToolCall):
                        raise UnsupportedToolError(tc.type or "custom", "litellm")
                    if tc.index >= len(full_tool_calls):
                        full_tool_calls.extend(
                            {"id": "", "name": "", "arguments": ""} for _ in range(tc.index - len(full_tool_calls) + 1)
                        )
                    acc = full_tool_calls[tc.index]
                    if tc.id:
                        acc["id"] = tc.id
                    if tc.function.name:
                        acc["name"] = tc.function.name
                    acc["arguments"] += tc.function.arguments or ""

        message: ModelMessage | None = None
        if full_content:
            message = ModelMessage(full_content)
            await context.send(message)

        calls = [
            ToolCallEvent(id=acc["id"], name=acc["name"], arguments=acc["arguments"])
            # An index gap leaves a placeholder accumulator that was never filled; it is not a call.
            for acc in full_tool_calls
            if acc["id"] and acc["name"]
        ]

        return ModelResponse(
            message=message,
            tool_calls=ToolCallsEvent(calls),
            usage=usage,
            model=resolved_model,
            provider="litellm",
            finish_reason=finish_reason,
            response_id=response_id,
        )
