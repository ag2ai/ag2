# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import re
from collections.abc import Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, cast

from fast_depends.library.serializer import SerializerProto

from ag2.compact import CompactionSummary
from ag2.events import (
    BaseEvent,
    BinaryInput,
    BinaryType,
    DataInput,
    DrainedModelRequest,
    Input,
    ModelRequest,
    ModelResponse,
    MultipartModelMessage,
    TextInput,
    ToolErrorEvent,
    ToolResultEvent,
    ToolResultsEvent,
    Usage,
    is_conversational,
)
from ag2.exceptions import UnsupportedInputError, UnsupportedToolError
from ag2.response import ResponseProto
from ag2.tools.final import FunctionToolSchema
from ag2.tools.schemas import ToolSchema

from .events import (
    BedrockReasoningEvent,
    BedrockReasoningResponse,
    _BedrockReplayGuard,
    _ConverseReplayScope,
    _replay_fingerprint,
    _unsupported_reasoning_content,
)

if TYPE_CHECKING:
    from types_aiobotocore_bedrock_runtime.literals import (
        ConversationRoleType,
        DocumentFormatType,
        ImageFormatType,
        VideoFormatType,
    )
    from types_aiobotocore_bedrock_runtime.type_defs import (
        ContentBlockTypeDef,
        ContentBlockUnionTypeDef,
        DocumentBlockTypeDef,
        ImageBlockTypeDef,
        JsonSchemaDefinitionTypeDef,
        MessageTypeDef,
        OutputConfigTypeDef,
        TokenUsageTypeDef,
        ToolResultBlockTypeDef,
        ToolResultContentBlockTypeDef,
        ToolSpecificationTypeDef,
        ToolTypeDef,
        ToolUseBlockTypeDef,
        VideoBlockTypeDef,
    )

logger = logging.getLogger(__name__)

_IMAGE_MEDIA_TO_FORMAT: "dict[str, ImageFormatType]" = {
    "image/png": "png",
    "image/jpeg": "jpeg",
    "image/gif": "gif",
    "image/webp": "webp",
}

_DOCUMENT_MEDIA_TO_FORMAT: "dict[str, DocumentFormatType]" = {
    "application/pdf": "pdf",
    "text/csv": "csv",
    "application/msword": "doc",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/vnd.ms-excel": "xls",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "text/html": "html",
    "text/plain": "txt",
    "text/markdown": "md",
}

_VIDEO_MEDIA_TO_FORMAT: "dict[str, VideoFormatType]" = {
    "video/x-matroska": "mkv",
    "video/quicktime": "mov",
    "video/mp4": "mp4",
    "video/webm": "webm",
    "video/x-flv": "flv",
    "video/mpeg": "mpeg",
    "video/x-ms-wmv": "wmv",
    "video/3gpp": "three_gp",
}

# Converse document names allow only alphanumerics, single spaces, hyphens, parentheses, brackets
_DOC_NAME_INVALID = re.compile(r"[^A-Za-z0-9\-()\[\] ]+")

# User filler for assistant-first histories (Converse requires a user turn first)
_CONTINUATION_TEXT = "Please continue."


def _ensure_additional_properties_false(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively add additionalProperties: false — Converse rejects any other value."""
    schema = dict(schema)

    if schema.get("type") == "object":
        schema.setdefault("additionalProperties", False)

    if "properties" in schema:
        schema["properties"] = {
            k: _ensure_additional_properties_false(v) if isinstance(v, dict) else v
            for k, v in schema["properties"].items()
        }

    if "$defs" in schema:
        schema["$defs"] = {
            k: _ensure_additional_properties_false(v) if isinstance(v, dict) else v for k, v in schema["$defs"].items()
        }

    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            schema[key] = [
                _ensure_additional_properties_false(item) if isinstance(item, dict) else item for item in schema[key]
            ]

    if "items" in schema and isinstance(schema["items"], dict):
        schema["items"] = _ensure_additional_properties_false(schema["items"])

    return schema


def response_proto_to_output_config(response: ResponseProto | None) -> "OutputConfigTypeDef | None":
    """Convert a ResponseProto to Converse outputConfig (native structured output).

    Converse expects the JSON schema as a serialized string inside
    ``textFormat.structure.jsonSchema``.
    """
    if not response or not response.json_schema:
        return None

    strict_schema = _ensure_additional_properties_false(response.json_schema)
    json_schema: JsonSchemaDefinitionTypeDef = {
        "schema": json.dumps(strict_schema),
        "name": response.name,
    }
    if response.description:
        json_schema["description"] = response.description

    return {
        "textFormat": {
            "type": "json_schema",
            "structure": {"jsonSchema": json_schema},
        },
    }


def _ensure_object_schema(params: dict[str, Any]) -> dict[str, Any]:
    """Converse requires toolSpec inputSchema.json to be type: object."""
    schema = dict(params)
    schema["type"] = "object"
    schema.setdefault("properties", {})
    return schema


def tool_to_api(t: ToolSchema) -> "ToolTypeDef":
    if isinstance(t, FunctionToolSchema):
        spec: ToolSpecificationTypeDef = {
            "name": t.function.name,
            "inputSchema": {"json": _ensure_object_schema(t.function.parameters)},
        }
        # Converse rejects empty description strings
        if t.function.description:
            spec["description"] = t.function.description
        return {"toolSpec": spec}

    raise UnsupportedToolError(t.type, "bedrock")


def _sanitize_document_name(name: str | None) -> str:
    """Strip characters Converse rejects in document names."""
    if not name:
        return "document"
    cleaned = _DOC_NAME_INVALID.sub(" ", name)
    cleaned = " ".join(cleaned.split())
    return cleaned or "document"


def _image_block(part: BinaryInput) -> "ImageBlockTypeDef":
    image_format = _IMAGE_MEDIA_TO_FORMAT.get(part.media_type)
    if image_format is None:
        raise UnsupportedInputError(f"BinaryInput({part.media_type})", "bedrock")
    return {"format": image_format, "source": {"bytes": part.data}}


def _document_block(part: BinaryInput) -> "DocumentBlockTypeDef":
    document_format = _DOCUMENT_MEDIA_TO_FORMAT.get(part.media_type)
    if document_format is None:
        raise UnsupportedInputError(f"BinaryInput({part.media_type})", "bedrock")
    return {
        "format": document_format,
        "name": _sanitize_document_name(part.vendor_metadata.get("filename")),
        "source": {"bytes": part.data},
    }


def _video_block(part: BinaryInput) -> "VideoBlockTypeDef":
    video_format = _VIDEO_MEDIA_TO_FORMAT.get(part.media_type)
    if video_format is None:
        raise UnsupportedInputError(f"BinaryInput({part.media_type})", "bedrock")
    return {"format": video_format, "source": {"bytes": part.data}}


def _input_to_text(inp: Input, serializer: SerializerProto) -> str:
    """Render a non-binary Input as Converse text — the one conversion both positions share."""
    if isinstance(inp, TextInput):
        return inp.content
    elif isinstance(inp, DataInput):
        return serializer.encode(inp.data).decode()
    # UrlInput / FileIdInput: Converse sources accept bytes only; no Files API
    raise UnsupportedInputError(type(inp).__name__, "bedrock")


def _input_to_block(inp: Input, serializer: SerializerProto) -> "ContentBlockTypeDef":
    """Convert an Input to a block in *message* position.

    Converse accepts different block sets in its two content positions — a message block may also
    carry ``toolUse``/``toolResult``/``audio``, a toolResult block ``json``/``searchResult`` — so
    each position owns the list of keys it may emit while the conversions stay shared. The two
    ladders look alike only because today's inputs land in the overlap; an ``audio`` input would
    belong in this one alone.
    """
    if isinstance(inp, BinaryInput):
        if inp.kind is BinaryType.IMAGE:
            return {"image": _image_block(inp)}
        elif inp.kind is BinaryType.DOCUMENT:
            return {"document": _document_block(inp)}
        elif inp.kind is BinaryType.VIDEO:
            return {"video": _video_block(inp)}
        raise UnsupportedInputError(f"BinaryInput({inp.kind.value})", "bedrock")
    return {"text": _input_to_text(inp, serializer)}


def _input_to_tool_result_block(inp: Input, serializer: SerializerProto) -> "ToolResultContentBlockTypeDef":
    """Convert an Input to a block in *toolResult* position. See :func:`_input_to_block`."""
    if isinstance(inp, BinaryInput):
        if inp.kind is BinaryType.IMAGE:
            return {"image": _image_block(inp)}
        elif inp.kind is BinaryType.DOCUMENT:
            return {"document": _document_block(inp)}
        elif inp.kind is BinaryType.VIDEO:
            return {"video": _video_block(inp)}
        raise UnsupportedInputError(f"BinaryInput({inp.kind.value})", "bedrock")
    return {"text": _input_to_text(inp, serializer)}


def _append_blocks(
    result: list["MessageTypeDef"],
    role: "ConversationRoleType",
    blocks: Sequence["ContentBlockUnionTypeDef"],
) -> None:
    """Append blocks, merging same-role runs (Converse requires user-first, alternating roles)."""
    if not blocks:
        return

    if result and result[-1]["role"] == role:
        # MessageTypeDef declares content as a Sequence; every run here was built as a list
        cast("list[ContentBlockUnionTypeDef]", result[-1]["content"]).extend(blocks)
        return

    if not result and role == "assistant":
        result.append({"role": "user", "content": [{"text": _CONTINUATION_TEXT}]})

    result.append({"role": role, "content": list(blocks)})


def _matches_response(blocks: Sequence["ContentBlockUnionTypeDef"], response: BedrockReasoningResponse) -> bool:
    # Histories written by earlier versions can contain blocks we cannot check.
    if (
        not any("reasoningContent" in block for block in blocks)
        or any(len(block) != 1 for block in blocks)
        or _unsupported_reasoning_content(kind for block in blocks for kind in block)
    ):
        return False
    # Policies can redact an assistant message as well as messages in its prefix.
    text_parts = [block["text"] for block in blocks if "text" in block]
    if isinstance(response.message, MultipartModelMessage):
        if text_parts != response.message.parts:
            return False
    elif "".join(text_parts) != (response.content or ""):
        return False
    native_calls = [block["toolUse"] for block in blocks if "toolUse" in block]
    try:
        return (
            response.replay_fingerprint == _replay_fingerprint(blocks)
            and len(native_calls) == len(response.tool_calls.calls)
            and all(
                native["toolUseId"] == call.id
                and native["name"] == call.name
                # Compare JSON, not Python values: Python equates true with 1.
                and json.dumps(native["input"], sort_keys=True, allow_nan=False)
                == json.dumps(json.loads(call.arguments or "{}"), sort_keys=True, allow_nan=False)
                == json.dumps(call.serialized_arguments, sort_keys=True, allow_nan=False)
                for native, call in zip(native_calls, response.tool_calls.calls, strict=True)
            )
        )
    except (KeyError, TypeError, ValueError):
        return False


def _starts_model_round(event: BaseEvent) -> bool:
    # A drain appended before sending tool results is not a new model trigger.
    return isinstance(event, ModelRequest) and not isinstance(event, DrainedModelRequest) and is_conversational(event)


def _is_client_handoff(response: ModelResponse, ids: set[str], previous_ids: set[str]) -> bool:
    # A handoff repeats pending calls from the preceding response. A forced
    # response with no preceding owner may itself have come from middleware.
    return (
        response.response_force
        and response.provider is None
        and response.message is None
        and bool(ids)
        and ids <= previous_ids
    )


def _replay_events(events: Iterable[BaseEvent]) -> Iterator[tuple[BaseEvent, set[str] | None]]:
    """Classify assistant turns consistently in both stored and policy-shaped history.

    ``None`` means an ordinary event; a set marks a reasoning response (possibly
    with no tool calls). The executor's handoff is not a new assistant turn.
    """
    guarded_ids: set[str] = set()
    previous_ids: set[str] = set()
    has_legacy_reasoning = False
    for event in events:
        if _starts_model_round(event):
            guarded_ids = set()
            previous_ids = set()
            has_legacy_reasoning = False
        elif isinstance(event, _BedrockReplayGuard):
            guarded_ids = set(event.call_ids)
            yield event, guarded_ids
            continue
        elif isinstance(event, BedrockReasoningEvent):
            has_legacy_reasoning = True
            continue
        elif isinstance(event, ModelResponse):
            call_ids = {call.id for call in event.tool_calls.calls}
            if not guarded_ids and _is_client_handoff(event, call_ids, previous_ids):
                continue
            previous_ids = call_ids
            if guarded_ids or has_legacy_reasoning or isinstance(event, BedrockReasoningResponse):
                yield event, call_ids | guarded_ids
                guarded_ids = set()
                has_legacy_reasoning = False
                continue
        yield event, None


def _replay_call_ids(events: Iterable[tuple[BaseEvent, set[str] | None]]) -> tuple[set[str], set[str]]:
    active: set[str] = set()
    known: set[str] = set()
    for event, ids in events:
        if _starts_model_round(event):
            active = set()
        elif isinstance(event, (ModelResponse, _BedrockReplayGuard)):
            active = ids or set()
            known.update(active)
    return active, known


def _next_tool_result_ids(
    events: Sequence[tuple[BaseEvent, set[str] | None]], wrapped_ids: set[str]
) -> dict[int, set[str]]:
    """Find results emitted after each replay response, before the next assistant turn."""
    result_ids: set[str] = set()
    by_response: dict[int, set[str]] = {}
    for index in reversed(range(len(events))):
        event, replay_ids = events[index]
        if isinstance(event, ToolResultsEvent):
            result_ids.update(r.parent_id for r in event.results if r.parent_id is not None)
        elif isinstance(event, (ToolResultEvent, ToolErrorEvent)):
            if event.parent_id is not None and event.parent_id not in wrapped_ids:
                result_ids.add(event.parent_id)
        elif isinstance(event, ModelResponse):
            if replay_ids:
                by_response[index] = result_ids
            result_ids = set()
    return by_response


def convert_messages(
    messages: Iterable[BaseEvent],
    serializer: SerializerProto,
    *,
    replay_scope: "_ConverseReplayScope | None" = None,
    stored_events: Iterable[BaseEvent] = (),
) -> list["MessageTypeDef"]:
    events = list(_replay_events(messages))
    required_replay_ids, known_replay_ids = _replay_call_ids(list(_replay_events(stored_events)) or events)
    emitted_call_ids: set[str] = set()
    replayed_call_ids: set[str] = set()

    # Mirror case: toolUse blocks whose result never persisted are dropped too.
    # Loose ToolResultEvent leaves count as resolving their parent.
    resolved_tool_ids: set[str] = set()
    for message, _ in events:
        if isinstance(message, ToolResultsEvent):
            for r in message.results:
                if r.parent_id:
                    resolved_tool_ids.add(r.parent_id)
        elif isinstance(message, (ToolResultEvent, ToolErrorEvent)) and message.parent_id:
            resolved_tool_ids.add(message.parent_id)

    # Pre-populate from wrappers so the loose-leaf fallback below doesn't
    # double-emit a toolResult that a later ToolResultsEvent also carries.
    emitted_result_ids = {
        r.parent_id
        for message, _ in events
        if isinstance(message, ToolResultsEvent)
        for r in message.results
        if r.parent_id is not None
    }

    following_results = _next_tool_result_ids(events, emitted_result_ids)
    result: list[MessageTypeDef] = []

    for index, (message, replay_ids) in enumerate(events):
        if isinstance(message, ModelResponse):
            content: list[ContentBlockTypeDef] = []
            if isinstance(message.message, MultipartModelMessage):
                content.extend({"text": part} for part in message.message.parts)
            elif message.message:
                content.append({"text": message.message.content})

            if replay_ids is not None:
                # A legacy, replaced or invalid response may contribute visible
                # text, but cannot supply either half of a signed tool round.
                call_ids = {call.id for call in message.tool_calls.calls}
                if (
                    isinstance(message, BedrockReasoningResponse)
                    and (blocks := message.replay_blocks)
                    and replay_scope is not None
                    and message.request_fingerprint == replay_scope.fingerprint(result)
                    and (not call_ids or call_ids <= following_results[index])
                    and _matches_response(blocks, message)
                ):
                    _append_blocks(result, "assistant", blocks)
                    emitted_call_ids.update(call_ids)
                    replayed_call_ids.update(call_ids)
                    continue
                # Drop invalid reasoning and both halves of its tool round, but
                # keep the policy's version of the visible answer.
                _append_blocks(result, "assistant", content)
                continue

            # Orphan toolUse blocks are dropped; assistant text is kept.
            for call in message.tool_calls.calls:
                if call.id in known_replay_ids:
                    continue
                if call.id not in resolved_tool_ids:
                    logger.warning(
                        "Dropping orphan toolUse id=%s name=%s (no matching toolResult). "
                        "See mappers.py comment for context.",
                        call.id,
                        call.name,
                    )
                    continue
                tool_use: ToolUseBlockTypeDef = {
                    "toolUseId": call.id,
                    "name": call.name,
                    "input": json.loads(call.arguments or "{}"),
                }
                content.append({"toolUse": tool_use})
                emitted_call_ids.add(call.id)
            _append_blocks(result, "assistant", content)

        elif isinstance(message, ToolResultsEvent):
            tool_results: list[ContentBlockTypeDef] = []
            for r in message.results:
                # Converse rejects a toolResult with no toolUse in the prior
                # turn — applies even when compaction removed every toolUse.
                # (A None parent_id never matches; spelling it out is what narrows toolUseId to str.)
                if r.parent_id is None or r.parent_id not in emitted_call_ids:
                    continue
                tool_result: ToolResultBlockTypeDef = {
                    "toolUseId": r.parent_id,
                    "content": [_input_to_tool_result_block(part, serializer) for part in r.result.parts],
                }
                if isinstance(r, ToolErrorEvent):
                    tool_result["status"] = "error"
                tool_results.append({"toolResult": tool_result})
            _append_blocks(result, "user", tool_results)

        elif isinstance(message, ModelRequest):
            _append_blocks(result, "user", [_input_to_block(inp, serializer) for inp in message.parts])

        elif isinstance(message, CompactionSummary):
            # Surface the summary as a user turn so it stays visible and gives a valid opening turn
            _append_blocks(result, "user", [{"text": f"[Summary of earlier conversation]\n{message.summary}"}])

        # Loose result whose ToolResultsEvent wrapper never persisted.
        elif (
            isinstance(message, (ToolResultEvent, ToolErrorEvent))
            and message.parent_id is not None
            and message.parent_id in emitted_call_ids
            and message.parent_id not in emitted_result_ids
        ):
            emitted_result_ids.add(message.parent_id)
            loose_result: ToolResultBlockTypeDef = {
                "toolUseId": message.parent_id,
                "content": [_input_to_tool_result_block(part, serializer) for part in message.result.parts],
            }
            if isinstance(message, ToolErrorEvent):
                loose_result["status"] = "error"
            _append_blocks(result, "user", [{"toolResult": loose_result}])

    if required_replay_ids:
        sent_result_ids = {
            block["toolResult"]["toolUseId"] for turn in result for block in turn["content"] if "toolResult" in block
        }
        if not required_replay_ids <= replayed_call_ids & sent_result_ids:
            raise ValueError(
                "Cannot replay the active Bedrock reasoning tool round: replay data is incomplete or "
                "the original conversation, system prompt, or tools changed. "
                "Keep them unchanged until the round completes."
            )
    return result


def normalize_usage(raw: "TokenUsageTypeDef | None") -> Usage:
    """Normalize Converse usage keys to standard format.

    With prompt caching, Converse's ``inputTokens`` counts only the uncached input;
    its prompt-caching guide has the whole input be ``inputTokens`` plus
    ``cacheReadInputTokens`` and ``cacheWriteInputTokens``. ``Usage`` counts the
    whole input in ``prompt_tokens`` (ADR 0036), so the cache counts are added here.
    A reported ``totalTokens`` below the whole input plus output is not believed.
    """
    if raw is None:
        return Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)

    cache_read = raw.get("cacheReadInputTokens")
    cache_write = raw.get("cacheWriteInputTokens")
    prompt = float(raw.get("inputTokens", 0)) + float(cache_read or 0) + float(cache_write or 0)
    completion = float(raw.get("outputTokens", 0))
    total = raw.get("totalTokens")
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=max(float(total), prompt + completion) if total is not None else prompt + completion,
        # Presence decides, not truthiness: a reported 0 is a measured cache miss.
        cache_read_input_tokens=None if cache_read is None else float(cache_read),
        cache_creation_input_tokens=None if cache_write is None else float(cache_write),
    )
