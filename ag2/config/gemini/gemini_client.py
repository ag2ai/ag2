# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Iterable, Sequence
from itertools import chain
from typing import Any, Literal, TypedDict
from uuid import uuid4

import google.auth
import google.genai as genai
import httpx
import httpx2
from fast_depends.library.serializer import SerializerProto
from google.genai import types
from google.oauth2 import service_account

from ag2.config.client import LLMClient
from ag2.context import ConversationContext
from ag2.events import (
    BaseEvent,
    BinaryResult,
    ModelMessage,
    ModelMessageChunk,
    ModelReasoning,
    ModelResponse,
    ToolCallEvent,
    ToolCallsEvent,
    Usage,
)
from ag2.response import ResponseProto
from ag2.tools.schemas import ToolSchema

from ._compat import build_http_options
from .events import GeminiServerToolCallEvent, GeminiServerToolResultEvent, GeminiToolCallEvent
from .mappers import (
    build_system_instruction,
    build_tool_config,
    build_tools,
    convert_messages,
    grounding_tool_name,
    normalize_usage,
    response_proto_to_config,
)

ThinkingLevel = Literal["low", "medium", "high"]

GeminiApiVersion = Literal["v1", "v1beta"]
"""Gemini Developer API versions. `v1beta` also serves the `-latest` aliases and some `-preview` models."""

VertexAIApiVersion = Literal["v1", "v1beta1"]
"""Vertex AI API versions."""


class CreateConfig(TypedDict, total=False):
    temperature: float | None
    top_p: float | None
    top_k: int | None
    max_output_tokens: int | None
    stop_sequences: list[str] | None
    presence_penalty: float | None
    frequency_penalty: float | None
    seed: int | None
    response_modalities: list[str] | None
    image_config: types.ImageConfig | None
    thinking_config: types.ThinkingConfig | None
    automatic_continuation: bool | None


def _credentials_from_file(path: str) -> google.auth.credentials.Credentials:
    """Load service-account credentials from a JSON key file.

    google-auth ships `py.typed` but leaves `from_service_account_file` unannotated, so the
    one suppression is confined here and the rest of the client keeps a real credentials type.
    """
    credentials: google.auth.credentials.Credentials = service_account.Credentials.from_service_account_file(  # type: ignore[no-untyped-call]
        path,
        scopes=["https://www.googleapis.com/auth/cloud-platform"],
    )
    return credentials


def _inline_data_to_binary(blob: types.Blob) -> BinaryResult:
    """Wrap a Gemini inline-data image part as a ``BinaryResult``.

    Image models (for example ``gemini-3.1-flash-image``) return generated
    images as ``inline_data`` parts. The media type is stashed under the
    ``media_type`` metadata key that ``reply.files`` consumers read.
    """
    metadata: dict[str, Any] = {}
    if blob.mime_type:
        metadata["media_type"] = blob.mime_type
    return BinaryResult(blob.data or b"", metadata=metadata)


class GeminiClient(LLMClient):
    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        vertexai: bool | None = None,
        credentials: google.auth.credentials.Credentials | str | None = None,
        project: str | None = None,
        location: str | None = None,
        http_client: httpx.AsyncClient | httpx2.AsyncClient | None = None,
        api_version: GeminiApiVersion | VertexAIApiVersion | None = None,
        streaming: bool = False,
        create_config: CreateConfig | None = None,
        cached_content: str | None = None,
    ) -> None:
        # An empty string is the same as "not provided": the SDK only falls
        # back to the environment variable when api_key is None.
        api_key = api_key or None
        # A string indicates a json credentials file, load into credentials
        resolved_credentials = _credentials_from_file(credentials) if isinstance(credentials, str) else credentials
        http_options = build_http_options(http_client, api_version)
        self._client = genai.Client(
            vertexai=vertexai,
            api_key=api_key,
            credentials=resolved_credentials,
            project=project,
            location=location,
            http_options=http_options,
        )
        self._model_name = model
        self._streaming = streaming
        self._create_config = create_config or {}
        self._cached_content = cached_content

    async def __call__(
        self,
        messages: Sequence[BaseEvent],
        context: "ConversationContext",
        *,
        tools: Iterable[ToolSchema],
        response_schema: ResponseProto[Any] | None,
        serializer: SerializerProto,
    ) -> ModelResponse:
        # `list` is invariant, so the SDK's wider element type needs a list of its own.
        contents: list[types.ContentUnion] = list(convert_messages(messages, serializer))

        if response_schema and response_schema.system_prompt:
            prompt: Iterable[str] = chain(context.prompt, (response_schema.system_prompt,))
        else:
            prompt = context.prompt

        system_instruction = build_system_instruction(prompt)
        tool_list = list(tools)
        gemini_tools = build_tools(tool_list)
        gemini_tool_config = build_tool_config(tool_list, vertexai=bool(self._client.vertexai))

        cache_kwargs: dict[str, Any] = {}
        if self._cached_content:
            cache_kwargs["cached_content"] = self._cached_content

        config = types.GenerateContentConfig(**{
            "system_instruction": system_instruction,
            "tools": gemini_tools,
            "tool_config": gemini_tool_config,
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True) if gemini_tools else None,
            **response_proto_to_config(response_schema),
            **self._create_config,
            **cache_kwargs,
        })

        if self._streaming:
            stream = await self._client.aio.models.generate_content_stream(
                model=self._model_name,
                contents=contents,
                config=config,
            )
            return await self._process_stream(stream, context)

        response = await self._client.aio.models.generate_content(
            model=self._model_name,
            contents=contents,
            config=config,
        )
        return await self._process_response(response, context)

    async def _process_response(
        self,
        response: types.GenerateContentResponse,
        context: "ConversationContext",
    ) -> ModelResponse:
        full_content: str = ""
        calls: list[ToolCallEvent] = []
        files: list[BinaryResult] = []

        for candidate in response.candidates or ():
            pending_code_call_id: str | None = None
            if candidate.content:
                for part in candidate.content.parts or ():
                    if part.thought and part.text:
                        await context.send(ModelReasoning(part.text))
                    elif part.text:
                        full_content += part.text
                    elif part.inline_data and part.inline_data.data:
                        files.append(_inline_data_to_binary(part.inline_data))
                    elif part.function_call:
                        fc = part.function_call
                        calls.append(
                            GeminiToolCallEvent(
                                id=fc.id or str(uuid4()),
                                name=fc.name or "",
                                arguments=json.dumps(dict(fc.args)) if fc.args else "{}",
                                thought_signature=part.thought_signature,
                            )
                        )
                    elif part.executable_code and (call_event := GeminiServerToolCallEvent.from_executable_code(part)):
                        pending_code_call_id = call_event.id
                        await context.send(call_event)
                    elif (
                        part.code_execution_result
                        and pending_code_call_id is not None
                        and (
                            result_event := GeminiServerToolResultEvent.from_code_execution_result(
                                part, parent_id=pending_code_call_id
                            )
                        )
                    ):
                        await context.send(result_event)
                        pending_code_call_id = None
            grounding = candidate.grounding_metadata if candidate.grounding_metadata else None
            if grounding:
                name = grounding_tool_name(grounding)
                gnd_call = GeminiServerToolCallEvent.from_grounding(grounding, name=name)
                await context.send(gnd_call)
                await context.send(
                    GeminiServerToolResultEvent.from_grounding(grounding, parent_id=gnd_call.id, name=name)
                )

        model_msg: ModelMessage | None = None
        if full_content:
            model_msg = ModelMessage(full_content)
            await context.send(model_msg)

        usage = Usage()
        if response.usage_metadata:
            usage = normalize_usage(response.usage_metadata)

        finish_reason = None
        if response.candidates:
            fr = response.candidates[0].finish_reason
            if fr is not None:
                finish_reason = fr.name.lower()

        return ModelResponse(
            message=model_msg,
            tool_calls=ToolCallsEvent(calls),
            usage=usage,
            model=self._model_name,
            provider="google",
            finish_reason=finish_reason,
            files=files,
        )

    async def _process_stream(
        self,
        stream: Any,
        context: "ConversationContext",
    ) -> ModelResponse:
        full_content: str = ""
        calls: list[ToolCallEvent] = []
        files: list[BinaryResult] = []
        usage = Usage()
        finish_reason: str | None = None
        pending_code_call_id: str | None = None
        last_grounding_metadata: types.GroundingMetadata | None = None

        async for chunk in stream:
            for candidate in chunk.candidates or ():
                if candidate.content:
                    for part in candidate.content.parts or ():
                        if part.thought and part.text:
                            await context.send(ModelReasoning(part.text))
                        elif part.text:
                            full_content += part.text
                            await context.send(ModelMessageChunk(part.text))
                        elif part.inline_data and part.inline_data.data:
                            files.append(_inline_data_to_binary(part.inline_data))
                        elif part.function_call:
                            fc = part.function_call
                            calls.append(
                                GeminiToolCallEvent(
                                    id=fc.id or str(uuid4()),
                                    name=fc.name or "",
                                    arguments=json.dumps(dict(fc.args)) if fc.args else "{}",
                                    thought_signature=part.thought_signature,
                                )
                            )
                        elif part.executable_code and (
                            call_event := GeminiServerToolCallEvent.from_executable_code(part)
                        ):
                            pending_code_call_id = call_event.id
                            await context.send(call_event)
                        elif (
                            part.code_execution_result
                            and pending_code_call_id is not None
                            and (
                                result_event := GeminiServerToolResultEvent.from_code_execution_result(
                                    part, parent_id=pending_code_call_id
                                )
                            )
                        ):
                            await context.send(result_event)
                            pending_code_call_id = None
                grounding = candidate.grounding_metadata if candidate.grounding_metadata else None
                if grounding:
                    last_grounding_metadata = grounding

            if chunk.usage_metadata:
                usage = normalize_usage(chunk.usage_metadata)

            if chunk.candidates:
                fr = chunk.candidates[0].finish_reason
                if fr is not None:
                    finish_reason = fr.name.lower()

        if last_grounding_metadata is not None:
            name = grounding_tool_name(last_grounding_metadata)
            gnd_call = GeminiServerToolCallEvent.from_grounding(last_grounding_metadata, name=name)
            await context.send(gnd_call)
            await context.send(
                GeminiServerToolResultEvent.from_grounding(last_grounding_metadata, parent_id=gnd_call.id, name=name)
            )

        message: ModelMessage | None = None
        if full_content:
            message = ModelMessage(full_content)
            await context.send(message)

        return ModelResponse(
            message=message,
            tool_calls=ToolCallsEvent(calls),
            usage=usage,
            model=self._model_name,
            provider="google",
            finish_reason=finish_reason,
            files=files,
        )
