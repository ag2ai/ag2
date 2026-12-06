# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import AsyncGenerator, Iterable, Sequence
from itertools import chain
from typing import TYPE_CHECKING, Any, TypedDict, cast

import dashscope
from dashscope import AioMultiModalConversation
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

from .mappers import convert_messages, normalize_usage, response_proto_to_format, tool_to_api

if TYPE_CHECKING:
    from dashscope import MultiModalConversationResponse

DASHSCOPE_INTL_BASE_URL = "https://dashscope-intl.aliyuncs.com/api/v1"


class CreateOptions(TypedDict, total=False):
    temperature: float | None
    top_p: float | None
    max_tokens: int | None
    stop: str | list[str] | None
    seed: int | None
    frequency_penalty: float | None
    presence_penalty: float | None


class DashScopeClient(LLMClient):
    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str = DASHSCOPE_INTL_BASE_URL,
        streaming: bool = False,
        create_options: CreateOptions | None = None,
    ) -> None:
        self._model = model
        self._api_key = api_key
        self._base_url = base_url
        self._streaming = streaming
        self._create_options = {k: v for k, v in (create_options or {}).items() if v is not None}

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

        ds_messages = convert_messages(prompt, messages, serializer)
        tools_list = [tool_to_api(t) for t in tools]

        kwargs: dict[str, Any] = {
            **self._create_options,
            "result_format": "message",
        }

        if tools_list:
            kwargs["tools"] = tools_list

        if r := response_proto_to_format(response_schema):
            kwargs["response_format"] = r

        # Set the base URL for this call (SDK uses a global)
        dashscope.base_http_api_url = self._base_url

        if self._streaming:
            return await self._call_streaming(ds_messages, kwargs, context)
        return await self._call_non_streaming(ds_messages, kwargs, context)

    async def _call_non_streaming(
        self,
        messages: list[dict[str, Any]],
        kwargs: dict[str, Any],
        context: "ConversationContext",
    ) -> ModelResponse:
        # Without `stream` the SDK answers one response; its stub declares the stream arm regardless.
        response = cast(
            "MultiModalConversationResponse",
            await AioMultiModalConversation.call(
                model=self._model,
                messages=messages,
                api_key=self._api_key,
                **kwargs,
            ),
        )

        if response.status_code != 200:
            raise RuntimeError(f"DashScope error: {response.code} - {response.message}")

        choice = response.output.choices[0]
        msg = choice.message

        if reasoning := msg.get("reasoning_content"):
            await context.send(ModelReasoning(reasoning))

        model_msg: ModelMessage | MultipartModelMessage | None = None
        content = msg.get("content")
        if isinstance(content, str) and content:
            model_msg = ModelMessage(content)
            await context.send(model_msg)
        elif isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict) and isinstance(text := block.get("text"), str) and text:
                    parts.append(text)
                    await context.send(ModelMessageChunk(text))
            if parts:
                model_msg = MultipartModelMessage(parts)

        calls = []
        for tc in msg.get("tool_calls") or []:
            args = tc["function"]["arguments"]
            calls.append(
                ToolCallEvent(
                    id=tc["id"],
                    name=tc["function"]["name"],
                    arguments=args if isinstance(args, str) else json.dumps(args),
                )
            )

        return ModelResponse(
            message=model_msg,
            tool_calls=ToolCallsEvent(calls),
            usage=normalize_usage(response.usage),
            model=self._model,
            provider="dashscope",
            finish_reason=choice.get("finish_reason"),
        )

    async def _call_streaming(
        self,
        messages: list[dict[str, Any]],
        kwargs: dict[str, Any],
        context: "ConversationContext",
    ) -> ModelResponse:
        # The SDK's stub declares a synchronous `Generator` here; the async call yields an async one.
        responses = cast(
            "AsyncGenerator[MultiModalConversationResponse]",
            await AioMultiModalConversation.call(
                model=self._model,
                messages=messages,
                api_key=self._api_key,
                stream=True,
                incremental_output=True,
                **kwargs,
            ),
        )

        full_content: str = ""
        usage = Usage()
        finish_reason: str | None = None
        # Keyed by call id: with incremental_output=True DashScope sends the
        # tool name in the first chunk and the arguments incrementally across
        # subsequent chunks, so accumulate fragments per call and emit one
        # ToolCallEvent per call once the stream ends.
        tool_accs: dict[str, dict[str, str]] = {}
        last_call_id: str | None = None

        async for chunk in responses:
            if chunk.status_code != 200:
                raise RuntimeError(f"DashScope error: {chunk.code} - {chunk.message}")

            if chunk.usage:
                usage = normalize_usage(chunk.usage)

            for choice in chunk.output.choices:
                if fr := choice.get("finish_reason"):
                    finish_reason = fr

                msg = choice.message

                # Use .get() because SDK's DictMixin.__getattr__ raises KeyError, not AttributeError
                # (Mark Sze) Have raised a PR to fix: https://github.com/dashscope/dashscope-sdk-python/pull/115
                if rc := msg.get("reasoning_content"):
                    await context.send(ModelReasoning(rc))

                content = msg.get("content")
                if isinstance(content, str) and content:
                    full_content += content
                    await context.send(ModelMessageChunk(content))
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and (text := block.get("text")):
                            full_content += text
                            await context.send(ModelMessageChunk(text))

                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    # Later fragments may omit the id (and name); attribute
                    # them to the most recent call.
                    call_id = tc.get("id") or last_call_id
                    if call_id is None:
                        continue
                    last_call_id = call_id
                    acc = tool_accs.setdefault(call_id, {"name": "", "arguments": ""})
                    if fn.get("name"):
                        acc["name"] = fn["name"]
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        acc["arguments"] += args
                    elif args is not None:
                        acc["arguments"] += json.dumps(args)

        message: ModelMessage | None = None
        if full_content:
            message = ModelMessage(full_content)
            await context.send(message)

        calls = [
            ToolCallEvent(id=call_id, name=acc["name"], arguments=acc["arguments"] or "{}")
            for call_id, acc in tool_accs.items()
            if acc["name"]
        ]

        return ModelResponse(
            message=message,
            tool_calls=ToolCallsEvent(calls),
            usage=usage,
            model=self._model,
            provider="dashscope",
            finish_reason=finish_reason,
        )
