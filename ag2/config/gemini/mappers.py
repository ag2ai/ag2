# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import logging
from collections.abc import Iterable
from typing import Any, cast
from urllib.parse import urlparse

from fast_depends.library.serializer import SerializerProto
from google.genai import types

from ag2.compact import CompactionSummary
from ag2.events import (
    BaseEvent,
    BinaryInput,
    BinaryType,
    DataInput,
    FileIdInput,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolResultsEvent,
    UrlInput,
    Usage,
)
from ag2.exceptions import UnsupportedInputError, UnsupportedToolError
from ag2.files.types import FileProvider, UploadedFile
from ag2.response import ResponseProto
from ag2.tools.builtin.code_execution import CodeExecutionToolSchema
from ag2.tools.builtin.file_search import FILE_SEARCH_TOOL_NAME, FileSearchToolSchema
from ag2.tools.builtin.google_maps import GOOGLE_MAPS_TOOL_NAME, GoogleMapsToolSchema
from ag2.tools.builtin.skills import SkillsToolSchema
from ag2.tools.builtin.web_fetch import WEB_FETCH_TOOL_NAME, WebFetchToolSchema
from ag2.tools.builtin.web_search import WEB_SEARCH_TOOL_NAME, WebSearchToolSchema
from ag2.tools.final import FunctionToolSchema
from ag2.tools.schemas import ToolSchema

from .events import GeminiServerToolCallEvent, GeminiServerToolResultEvent, GeminiToolCallEvent

logger = logging.getLogger(__name__)

# Google's documented placeholder for a function call that has no real signature.
SKIP_THOUGHT_SIGNATURE = b"skip_thought_signature_validator"


def response_proto_to_config(response: ResponseProto | None) -> types.GenerateContentConfigDict:
    """Convert a ResponseProto to Gemini GenerateContentConfig kwargs."""
    if not response or not response.json_schema:
        return {}

    return {
        "response_mime_type": "application/json",
        "response_json_schema": response.json_schema,
    }


def build_system_instruction(
    system_prompt: Iterable[str],
) -> str | None:
    """Join system prompt parts into a single string for Gemini's system_instruction."""
    joined = "\n".join(system_prompt)
    return joined or None


def _strip_additional_properties(node: Any) -> Any:
    """Recursively remove ``additionalProperties`` from a JSON Schema.

    Gemini's API rejects ``additionalProperties`` when it appears
    inside ``anyOf`` / ``oneOf`` branches (the proto field is named
    ``additional_properties`` and only allowed in specific positions).
    Gemini doesn't enforce additional-properties anyway, so dropping
    everywhere is safe.
    """
    if isinstance(node, dict):
        result: dict[str, Any] = {}
        for key, value in node.items():
            if key == "additionalProperties":
                continue
            if key in {"default", "const", "enum", "examples"}:
                # Literal instance values, not schemas: never rewrite them.
                result[key] = value
            elif key in {
                "properties",
                "patternProperties",
                "$defs",
                "definitions",
                "dependentSchemas",
                "dependentRequired",
                "dependencies",
            } and isinstance(value, dict):
                # Keys here are user-defined names, not schema keywords: a
                # parameter may legitimately be named "additionalProperties".
                result[key] = {name: _strip_additional_properties(schema) for name, schema in value.items()}
            else:
                result[key] = _strip_additional_properties(value)
        return result
    if isinstance(node, list):
        return [_strip_additional_properties(v) for v in node]
    return node


def _ensure_object_schema(params: dict[str, Any]) -> dict[str, Any]:
    """Gemini requires every function's parameters schema to be type=object.

    Parameterless functions produce ``{"type": "null"}`` (from pydantic/fast_depends)
    or ``{}`` — both rejected by Gemini with ``INVALID_ARGUMENT``.
    Normalise to ``{"type": "object", "properties": {}}``.

    Strips ``additionalProperties`` recursively because Gemini
    rejects it inside ``anyOf`` branches.
    """
    raw_type = str(params.get("type", "")).lower()
    if not params or raw_type in ("null", "none", ""):
        return {"type": "object", "properties": {}}
    return cast(dict[str, Any], _strip_additional_properties(params))


def build_tools(schemas: list[ToolSchema]) -> list[types.Tool] | None:
    """Build Gemini tool objects from a list of ToolSchemas."""
    function_declarations: list[types.FunctionDeclaration] = []
    extra_tools: list[types.Tool] = []

    for t in schemas:
        if isinstance(t, FunctionToolSchema):
            function_declarations.append(
                types.FunctionDeclaration(
                    name=t.function.name,
                    description=t.function.description,
                    parameters_json_schema=_ensure_object_schema(t.function.parameters),
                )
            )

        elif isinstance(t, WebSearchToolSchema):
            extra_tools.append(types.Tool(google_search=types.GoogleSearch(exclude_domains=t.blocked_domains or None)))

        elif isinstance(t, WebFetchToolSchema):
            extra_tools.append(types.Tool(url_context=types.UrlContext()))

        elif isinstance(t, CodeExecutionToolSchema):
            extra_tools.append(types.Tool(code_execution=types.ToolCodeExecution()))

        elif isinstance(t, FileSearchToolSchema):
            if not t.store_names:
                raise UnsupportedToolError(t.type, "gemini")
            extra_tools.append(
                types.Tool(
                    file_search=types.FileSearch(
                        file_search_store_names=t.store_names,
                        top_k=t.max_num_results,
                        metadata_filter=t.metadata_filter,
                    )
                )
            )

        elif isinstance(t, GoogleMapsToolSchema):
            extra_tools.append(types.Tool(google_maps=types.GoogleMaps(enable_widget=t.enable_widget or None)))

        elif isinstance(t, SkillsToolSchema):
            raise UnsupportedToolError(t.type, "gemini")

        else:
            raise UnsupportedToolError(t.type, "gemini")

    result: list[types.Tool] = []
    if function_declarations:
        result.append(types.Tool(function_declarations=function_declarations))
    result.extend(extra_tools)

    return result or None


#: Schemas ``build_tools`` maps onto Gemini's server-side (builtin) tools.
SERVER_SIDE_SCHEMAS: tuple[type[ToolSchema], ...] = (
    WebSearchToolSchema,
    WebFetchToolSchema,
    CodeExecutionToolSchema,
    FileSearchToolSchema,
    GoogleMapsToolSchema,
)


def build_tool_config(schemas: list[ToolSchema], *, vertexai: bool = False) -> types.ToolConfig | None:
    """Build a Gemini ToolConfig for schemas that require one.

    Google Maps geo-biasing (lat/lng) needs a ``retrieval_config``.

    Returns ``None`` when nothing needs a config.
    """
    config: types.ToolConfig | None = None

    for t in schemas:
        if isinstance(t, GoogleMapsToolSchema) and t.latitude is not None and t.longitude is not None:
            config = config or types.ToolConfig()
            config.retrieval_config = types.RetrievalConfig(
                lat_lng=types.LatLng(latitude=t.latitude, longitude=t.longitude),
                language_code=t.language_code,
            )

    mixes_server_side_with_functions = any(isinstance(t, SERVER_SIDE_SCHEMAS) for t in schemas) and any(
        isinstance(t, FunctionToolSchema) for t in schemas
    )
    if mixes_server_side_with_functions and not vertexai:
        config = config or types.ToolConfig()
        config.include_server_side_tool_invocations = True

    return config


_URL_EXTENSION_TO_MIME: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".flv": "video/x-flv",
    ".wmv": "video/x-ms-wmv",
    ".3gp": "video/3gpp",
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".html": "text/html",
    ".csv": "text/csv",
    ".json": "application/json",
    ".xml": "text/xml",
    ".md": "text/markdown",
}


def _mime_from_url(url: str) -> str | None:
    """Infer MIME type from URL path extension, or None if unknown."""
    path = urlparse(url).path
    dot = path.rfind(".")
    if dot != -1:
        ext = path[dot:].lower().split("?", 1)[0]
        mime = _URL_EXTENSION_TO_MIME.get(ext)
        if mime:
            return mime
    return None


def _media_resolution(value: Any) -> Any:
    """Coerce a vendor_metadata ``media_resolution`` into the SDK's Part shape.

    ``Part.media_resolution`` is a ``PartMediaResolution`` model, not a bare
    enum, so a level given as a string (the documented form) has to be wrapped —
    assigning it directly leaves the Part serializing to the wrong wire shape.
    """
    if isinstance(value, types.PartMediaResolution):
        return value
    if isinstance(value, dict):
        return types.PartMediaResolution(**value)
    return types.PartMediaResolution(level=value)


def _apply_vendor_metadata(part: types.Part, metadata: dict[str, Any]) -> None:
    """Apply Gemini-specific vendor_metadata fields to a Part."""
    if not metadata:
        return

    if "media_resolution" in metadata:
        part.media_resolution = _media_resolution(metadata["media_resolution"])

    if "video_metadata" in metadata:
        vm = metadata["video_metadata"]
        if isinstance(vm, dict):
            part.video_metadata = types.VideoMetadata(**vm)
        else:
            part.video_metadata = vm

    if "display_name" in metadata:
        if part.inline_data is not None:
            part.inline_data.display_name = metadata["display_name"]
        elif part.file_data is not None:
            part.file_data.display_name = metadata["display_name"]


def convert_messages(
    messages: Iterable[BaseEvent],
    serializer: SerializerProto,
) -> list[types.Content]:
    result: list[types.Content] = []

    for message in messages:
        if isinstance(message, ModelResponse):
            parts: list[types.Part] = []
            if message.message:
                parts.append(types.Part.from_text(text=message.message.content))
            for call in message.tool_calls.calls:
                fc_part = types.Part(
                    function_call=types.FunctionCall(
                        id=call.id,
                        name=call.name,
                        args=call.replay_arguments_dict(),
                    ),
                )
                if isinstance(call, GeminiToolCallEvent) and call.thought_signature is not None:
                    fc_part.thought_signature = call.thought_signature
                parts.append(fc_part)
            if parts:
                result.append(types.Content(role="model", parts=parts))

        elif isinstance(message, (GeminiServerToolCallEvent, GeminiServerToolResultEvent)):
            if message.part is not None:
                if result and result[-1].role == "model":
                    parts_existing = list(result[-1].parts or ())
                    parts_existing.append(message.part)
                    result[-1] = types.Content(role="model", parts=parts_existing)
                else:
                    result.append(types.Content(role="model", parts=[message.part]))

        elif isinstance(message, ToolResultsEvent):
            parts_list: list[types.Part] = []
            for r in message.results:
                text_chunks: list[str] = []
                media_parts: list[types.FunctionResponsePart] = []
                for part in r.result.parts:
                    if isinstance(part, TextInput):
                        text_chunks.append(part.content)
                    elif isinstance(part, DataInput):
                        text_chunks.append(serializer.encode(part.data).decode())
                    elif isinstance(part, BinaryInput) and part.kind in (BinaryType.IMAGE, BinaryType.DOCUMENT):
                        media_parts.append(
                            types.FunctionResponsePart.from_bytes(data=part.data, mime_type=part.media_type)
                        )
                    elif isinstance(part, UrlInput) and part.kind in (BinaryType.IMAGE, BinaryType.DOCUMENT):
                        media_parts.append(
                            types.FunctionResponsePart.from_uri(file_uri=part.url, mime_type=_mime_from_url(part.url))
                        )
                    else:
                        raise UnsupportedInputError(type(part).__name__, "gemini")

                if text_chunks:
                    result_value = text_chunks[0] if len(text_chunks) == 1 else text_chunks
                    response_dict: dict[str, Any] = {"result": result_value}
                else:
                    response_dict = {}

                parts_list.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=r.parent_id,
                            name=r.name or "",
                            response=response_dict,
                            parts=media_parts or None,
                        ),
                    )
                )
            result.append(types.Content(role="user", parts=parts_list))

        elif isinstance(message, ModelRequest):
            request_parts: list[types.Part] = []
            for inp in message.parts:
                if isinstance(inp, TextInput):
                    request_parts.append(types.Part.from_text(text=inp.content))

                elif isinstance(inp, DataInput):
                    request_parts.append(types.Part.from_text(text=serializer.encode(inp.data).decode()))

                elif isinstance(inp, UrlInput):
                    mime = _mime_from_url(inp.url)
                    if mime is not None:
                        request_parts.append(types.Part.from_uri(file_uri=inp.url, mime_type=mime))
                    else:
                        request_parts.append(types.Part(file_data=types.FileData(file_uri=inp.url)))

                elif isinstance(inp, FileIdInput):
                    if (
                        isinstance(inp, UploadedFile)
                        and inp.provider is not None
                        and inp.provider is not FileProvider.GEMINI
                    ):
                        raise UnsupportedInputError(
                            f"file uploaded via '{inp.provider.value}' cannot be used with '{FileProvider.GEMINI.value}'",
                            "gemini",
                        )
                    file_uri = f"https://generativelanguage.googleapis.com/v1beta/{inp.file_id}"
                    request_parts.append(types.Part(file_data=types.FileData(file_uri=file_uri)))

                elif isinstance(inp, BinaryInput):
                    binary_part = types.Part.from_bytes(data=inp.data, mime_type=inp.media_type)
                    _apply_vendor_metadata(binary_part, inp.vendor_metadata)
                    request_parts.append(binary_part)

                else:
                    raise UnsupportedInputError(type(inp).__name__, "gemini")

            if request_parts:
                result.append(types.Content(role="user", parts=request_parts))

        elif isinstance(message, CompactionSummary):
            # Surface the summary as a user turn so it stays visible and gives a valid opening turn
            summary = types.Part.from_text(text=f"[Summary of earlier conversation]\n{message.summary}")
            result.append(types.Content(role="user", parts=[summary]))

    _sign_current_turn_calls(result)
    return result


def _sign_current_turn_calls(contents: list[types.Content]) -> None:
    """Give each current-turn model step a signature on its first function call.

    Gemini 3 rejects a request whose current turn (everything after the last user
    message that is not a function response) has a function call step without a
    ``thought_signature``. Only the first call of a step carries one.
    """
    turn_start = 0
    for index, content in enumerate(contents):
        if content.role == "user" and any(part.function_response is None for part in content.parts or ()):
            turn_start = index + 1

    for content in contents[turn_start:]:
        if content.role != "model":
            continue
        first_call = next((part for part in content.parts or () if part.function_call is not None), None)
        if first_call is None or first_call.thought_signature is not None:
            continue
        call = cast(types.FunctionCall, first_call.function_call)
        logger.warning(
            "Gemini function call %r (id=%s) has no thought_signature; sending the skip placeholder",
            call.name,
            call.id,
        )
        first_call.thought_signature = SKIP_THOUGHT_SIGNATURE


def normalize_usage(metadata: types.GenerateContentResponseUsageMetadata) -> Usage:
    """Build usage from Gemini UsageMetadata, normalizing to standard keys."""

    cache_read = _to_float(metadata.cached_content_token_count) or None
    thinking = _to_float(metadata.thoughts_token_count) or None
    # Tokens a tool's output put into the prompt (grounding, code execution) are
    # billed as prompt but counted apart, and the total counts them: leaving
    # them out would put prompt plus completion below it.
    prompt = _to_float(metadata.prompt_token_count)
    tool_use_prompt = _to_float(metadata.tool_use_prompt_token_count)
    if tool_use_prompt is not None:
        prompt = (prompt or 0.0) + tool_use_prompt
    completion = _to_float(metadata.candidates_token_count)
    # Gemini reports thoughts beside candidates; completion includes both,
    # with thinking_tokens retained as the reasoning breakdown.
    if thinking is not None:
        completion = (completion or 0.0) + thinking
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=_to_float(metadata.total_token_count),
        cache_read_input_tokens=cache_read,
        thinking_tokens=thinking,
    )


def _to_float(value: Any) -> float | None:
    return float(value) if value is not None else None


def grounding_tool_name(gm: types.GroundingMetadata) -> str:
    # Chunk type is the authoritative signal: Google Maps grounding also populates
    # web_search_queries, so the chunk kind must be checked before falling back to
    # the queries heuristic — otherwise maps/file_search grounding is misread as web_search.
    chunks = gm.grounding_chunks or []
    if any(c.maps for c in chunks):
        return GOOGLE_MAPS_TOOL_NAME
    if any(c.retrieved_context for c in chunks):
        return FILE_SEARCH_TOOL_NAME
    if gm.web_search_queries:
        return WEB_SEARCH_TOOL_NAME
    return WEB_FETCH_TOOL_NAME
