# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

from fast_depends.library.serializer import SerializerProto

from ag2.compact import CompactionSummary
from ag2.events import (
    BaseEvent,
    BinaryInput,
    BinaryType,
    DataInput,
    DrainedModelRequest,
    Input,
    ModelMessage,
    ModelMessageChunk,
    ModelReasoning,
    ModelRequest,
    ModelResponse,
    MultipartModelMessage,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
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
    _matches_tool_use,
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
        ContentBlockDeltaTypeDef,
        ContentBlockOutputTypeDef,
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
        ToolUseBlockOutputTypeDef,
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
        # Unconditional: a dict-typed field arrives with additionalProperties as a
        # schema (e.g. {"type": "integer"}), which Converse rejects just the same.
        schema["additionalProperties"] = False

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

    if "prefixItems" in schema and isinstance(schema["prefixItems"], list):
        schema["prefixItems"] = [
            _ensure_additional_properties_false(item) if isinstance(item, dict) else item
            for item in schema["prefixItems"]
        ]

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
            # Tool parameters go through the same normalization as response
            # schemas: Converse rejects any non-false additionalProperties.
            "inputSchema": {"json": _ensure_additional_properties_false(_ensure_object_schema(t.function.parameters))},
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


def _matches_original_calls(
    blocks: Sequence["ContentBlockUnionTypeDef"],
    response: BedrockReasoningResponse,
    call_rounds: Mapping["_CallIdentity", "_AssistantRound | None"],
) -> bool:
    native_calls = (block["toolUse"] for block in blocks if "toolUse" in block)
    for native, call in zip(native_calls, response.tool_calls.calls, strict=True):
        # A policy can rebuild a call without carrying over its live decoded view.
        turn = call_rounds.get(_call_key(call))
        original = turn.calls.get(call.id, call) if turn is not None else call
        if original is not call and not _matches_tool_use(native, original):
            return False
    return True


class _CallIdentity(NamedTuple):
    id: str
    created_at: float


def _call_key(call: ToolCallEvent) -> _CallIdentity:
    # Tool IDs can recur. Creation time survives storage and policy copies;
    # it identifies an occurrence, not an ordering against a client's clock.
    return _CallIdentity(call.id, call.created_at)


class _ResultIdentity(NamedTuple):
    parent_id: str
    created_at: float


def _result_key(result: ToolResultEvent) -> _ResultIdentity:
    return _ResultIdentity(result.parent_id, result.created_at)


@dataclass(frozen=True, slots=True)
class _RoundResult:
    event: ToolResultEvent
    batched: bool

    @property
    def key(self) -> _ResultIdentity:
        return _result_key(self.event)


@dataclass(frozen=True, slots=True)
class _AssistantRound:
    response: ModelResponse
    replay_ids: set[str] | None
    calls: dict[str, ToolCallEvent]
    results: list[_RoundResult] = field(default_factory=list)

    def accepts_handoff(self, response: ModelResponse) -> bool:
        if not (response.response_force and response.provider is None and response.message is None):
            return False
        calls = {_call_key(call) for call in self.response.tool_calls.calls}
        return bool(response.tool_calls) and all(_call_key(call) in calls for call in response.tool_calls.calls)

    def matches_obligation(self, required: "_AssistantRound | _BedrockReplayGuard | None") -> bool:
        if not isinstance(required, _AssistantRound):
            return False
        source, target = required.response, self.response
        return (
            isinstance(source, BedrockReasoningResponse)
            and isinstance(target, BedrockReasoningResponse)
            and source.request_fingerprint == target.request_fingerprint
            and source.replay_fingerprint == target.replay_fingerprint
            and tuple(map(_call_key, source.tool_calls.calls)) == tuple(map(_call_key, target.tool_calls.calls))
            and required.replay_ids is not None
            and required.replay_ids <= self.calls.keys()
        )


@dataclass(slots=True)
class _History:
    turns: list[_AssistantRound | ModelRequest | CompactionSummary] = field(default_factory=list)
    active: _AssistantRound | _BedrockReplayGuard | None = None
    required_replay_ids: set[str] = field(default_factory=set)
    handoffs: dict[_CallIdentity, str] = field(default_factory=dict)
    call_rounds: dict[_CallIdentity, _AssistantRound | None] = field(default_factory=dict)
    result_sources: dict[_ResultIdentity, tuple[_AssistantRound | None, str | None]] = field(default_factory=dict)

    def add_response(self, response: ModelResponse, guard: set[str], legacy: bool) -> _AssistantRound:
        calls = response.tool_calls.calls
        ids = Counter(call.id for call in calls)
        requires_replay = (
            bool(guard)
            or legacy
            or isinstance(response, BedrockReasoningResponse)
            or any(call.vendor_metadata.get("bedrock_requires_reasoning_replay") is True for call in calls)
        )
        turn = _AssistantRound(
            response,
            ids.keys() | guard if requires_replay else None,
            {call.id: call for call in calls if ids[call.id] == 1},
        )
        self.turns.append(turn)
        self.active = turn if turn.replay_ids else None
        if turn.replay_ids is not None:
            self.required_replay_ids.update(turn.replay_ids)
        for call in calls:
            key = _call_key(call)
            self.call_rounds[key] = None if key in self.call_rounds else turn
        return turn

    def result_owner(self, key: _ResultIdentity) -> _AssistantRound | None:
        turn, name = self.result_sources.get(key, (None, None))
        if turn is None or (call := turn.calls.get(key.parent_id)) is None:
            return None
        occurrence = _call_key(call)
        alias = self.handoffs.get(occurrence)
        if self.call_rounds[occurrence] is turn and (alias is None or name in (None, call.name, alias)):
            return turn
        return None

    def call_requires_replay(self, call: ToolCallEvent) -> bool:
        original = self.call_rounds.get(_call_key(call))
        # An ID may be reused by an ordinary call, but an unknown occurrence
        # cannot recast an ID that required replay as ordinary.
        return original.replay_ids is not None if original is not None else call.id in self.required_replay_ids


def _fold_history(events: Iterable[BaseEvent]) -> _History:
    history = _History()
    current: _AssistantRound | None = None  # Candidate owner of subsequent results.
    pending: _AssistantRound | None = None  # Candidate source of a client handoff.
    legacy = False
    for event in events:
        if isinstance(event, ModelRequest):
            history.turns.append(event)
            # Status projections and drains are visible without starting a round.
            if not isinstance(event, DrainedModelRequest) and is_conversational(event):
                current = pending = history.active = None
                legacy = False
        elif isinstance(event, CompactionSummary):
            history.turns.append(event)
            current = None
        elif isinstance(event, _BedrockReplayGuard):
            history.active = event if event.call_ids else None
            history.required_replay_ids.update(event.call_ids)
            current = None
        elif isinstance(event, BedrockReasoningEvent):
            legacy = True
        elif isinstance(event, ModelResponse):
            guard = history.active if isinstance(history.active, _BedrockReplayGuard) else None
            if guard is None and pending is not None and pending.accepts_handoff(event):
                for call in event.tool_calls.calls:
                    history.handoffs.setdefault(_call_key(call), call.name)
                continue
            current = pending = history.add_response(event, set(guard.call_ids) if guard else set(), legacy)
            legacy = False
        elif isinstance(event, (ToolResultsEvent, ToolResultEvent)):
            batched = isinstance(event, ToolResultsEvent)
            batch = event.results if isinstance(event, ToolResultsEvent) else [event]
            for result in batch:
                entry = _RoundResult(result, batched)
                # A later copy can neither take ownership nor disown the first result.
                history.result_sources.setdefault(entry.key, (current, result.name))
                if current is not None:
                    current.results.append(entry)
            # Only a batch owned by the pending round can close its handoff window.
            if (
                batched
                and pending is not None
                and {call.id for call in pending.response.tool_calls.calls}
                <= {result.parent_id for result in batch if history.result_owner(_result_key(result)) is pending}
            ):
                pending = None
    return history


@dataclass(slots=True)
class _ConverseMessages:
    messages: list["MessageTypeDef"] = field(default_factory=list)
    _content: list["ContentBlockUnionTypeDef"] = field(default_factory=list)

    def append(self, role: "ConversationRoleType", blocks: Sequence["ContentBlockUnionTypeDef"]) -> None:
        if not blocks:
            return
        if self.messages and self.messages[-1]["role"] == role:
            self._content.extend(blocks)
            return
        if not self.messages and role == "assistant":
            self.messages.append({"role": "user", "content": [{"text": _CONTINUATION_TEXT}]})
        self._content = list(blocks)
        self.messages.append({"role": role, "content": self._content})


def _ordinary_blocks(
    turn: _AssistantRound, matches: dict[str, ToolResultEvent], authority: _History
) -> list["ContentBlockTypeDef"]:
    """Render text and ordinary tool uses; discard matches for any omitted use."""
    message = turn.response.message
    content: list[ContentBlockTypeDef] = []
    if isinstance(message, MultipartModelMessage):
        content.extend({"text": part} for part in message.parts)
    elif message:
        content.append({"text": message.content})
    if turn.replay_ids is not None:
        matches.clear()
        return content  # Invalid or legacy reasoning can supply only visible text.

    for call in turn.response.tool_calls.calls:
        if authority.call_requires_replay(call):
            matches.pop(call.id, None)
            continue  # A policy replacement cannot turn a replay obligation into an ordinary call.
        if call.id not in matches:
            logger.warning(
                "Dropping orphan toolUse id=%s name=%s (no matching toolResult). See mappers.py comment for context.",
                call.id,
                call.name,
            )
            continue
        content.append({
            "toolUse": {"toolUseId": call.id, "name": call.name, "input": json.loads(call.arguments or "{}")}
        })
    return content


def _matches_in_round(turn: _AssistantRound, history: _History, stored: _History | None) -> dict[str, ToolResultEvent]:
    requires_replay = turn.replay_ids is not None
    batched_ids = {entry.event.parent_id for entry in turn.results if entry.batched}
    chosen: dict[str, _RoundResult] = {}
    for entry in turn.results:
        identity = entry.key
        # A shaped batch supersedes its loose leaf even if no batch occurrence is valid.
        if not entry.batched and identity.parent_id in batched_ids:
            continue
        call = turn.calls.get(identity.parent_id)
        if call is None or history.call_rounds[key := _call_key(call)] is not turn:
            continue
        # Only storage can vouch for a result that requires replay. Once an ordinary
        # result has been stored, it also cannot migrate to a different occurrence.
        source = stored if stored is not None and (requires_replay or identity in stored.result_sources) else history
        owner = source.result_owner(identity)
        if owner is None or source.call_rounds.get(key) is not owner or (requires_replay and owner.replay_ids is None):
            continue
        if (previous := chosen.get(call.id)) is not None:
            if requires_replay and previous.key != identity:
                return {}
            continue
        chosen[call.id] = entry

    if requires_replay and stored is not None:
        # A policy cannot hide independent submissions by retaining only one.
        for call_id, entry in chosen.items():
            original = stored.call_rounds[_call_key(turn.calls[call_id])]
            if original is not None and any(
                other.event.parent_id == call_id
                and other.key != entry.key
                and stored.result_owner(other.key) is original
                for other in original.results
            ):
                return {}
    return {key: entry.event for key, entry in chosen.items()}


def convert_messages(
    messages: Iterable[BaseEvent],
    serializer: SerializerProto,
    *,
    replay_scope: "_ConverseReplayScope | None" = None,
    stored_events: Iterable[BaseEvent] = (),
) -> list["MessageTypeDef"]:
    saved = list(stored_events)
    stored = _fold_history(saved) if saved else None
    history = _fold_history(messages)
    # Stored rounds prove ownership and replay obligations; only shaped rounds emit blocks.
    authority = stored or history
    active_replayed = authority.active is None
    wire = _ConverseMessages()
    for turn in history.turns:
        if isinstance(turn, ModelRequest):
            wire.append("user", [_input_to_block(inp, serializer) for inp in turn.parts])
            continue
        if isinstance(turn, CompactionSummary):
            wire.append("user", [{"text": f"[Summary of earlier conversation]\n{turn.summary}"}])
            continue
        matches = _matches_in_round(turn, history, stored)
        response = turn.response
        content: Sequence[ContentBlockUnionTypeDef]
        if (
            isinstance(response, BedrockReasoningResponse)
            and response.replay_fingerprint is not None
            and replay_scope is not None
            # A native turn cannot be merged into preceding assistant text.
            and (not wire.messages or wire.messages[-1]["role"] == "user")
            and response.request_fingerprint == replay_scope.fingerprint(wire.messages)
            and turn.replay_ids is not None
            and turn.replay_ids <= turn.calls.keys() <= matches.keys()
            and (native := response._unchanged_blocks())
            and _matches_original_calls(native, response, authority.call_rounds)
        ):
            content = native
            active_replayed |= turn.matches_obligation(authority.active)
        else:
            content = _ordinary_blocks(turn, matches, authority)
        wire.append("assistant", content)
        # Claude requires results before other user content, including status and drains.
        wire.append("user", [_tool_result_block(event, serializer) for event in matches.values()])

    if not active_replayed:
        raise ValueError(
            "Cannot replay the active Bedrock reasoning tool round: replay data is incomplete or "
            "the original conversation, system prompt, or tools changed. "
            "Keep them unchanged until the round completes."
        )
    return wire.messages


def _tool_result_block(event: ToolResultEvent, serializer: SerializerProto) -> "ContentBlockTypeDef":
    tool_result: ToolResultBlockTypeDef = {
        "toolUseId": event.parent_id,
        "content": [_input_to_tool_result_block(part, serializer) for part in event.result.parts],
    }
    if isinstance(event, ToolErrorEvent):
        tool_result["status"] = "error"
    return {"toolResult": tool_result}


def convert_stream_delta(delta: "ContentBlockDeltaTypeDef") -> ModelMessageChunk | ModelReasoning | None:
    if (text := delta.get("text")) is not None:
        return ModelMessageChunk(text) if text else None
    if "reasoningContent" in delta and (reasoning := delta["reasoningContent"].get("text")):
        return ModelReasoning(reasoning)
    return None


def convert_response(
    blocks: Sequence["ContentBlockOutputTypeDef"],
    *,
    stop_reason: str | None,
    usage: Usage,
    model: str,
    request_fingerprint: str,
    stream_arguments: Mapping[int, str] | None = None,
    content_kinds: set[str] | None = None,
    blocks_complete: bool = True,
) -> tuple[ModelResponse, list[ModelReasoning]]:
    """Map SDK blocks from either Converse operation, after stream assembly if needed.

    Stream arguments are indexed by position in ``blocks``. ``content_kinds``
    also includes stream kinds that could not be assembled into SDK blocks.
    """
    streaming = stream_arguments is not None
    operation = "ConverseStream" if streaming else "Converse"
    if content_kinds is None:
        content_kinds = {kind for block in blocks for kind in block}

    has_calls = any("toolUse" in block for block in blocks)
    if (stop_reason == "tool_use") != has_calls:
        raise ValueError(f"Incomplete Bedrock {operation} response: inconsistent tool calls and stopReason")

    calls: list[ToolCallEvent] = []
    observations: list[ModelReasoning] = []
    for index, block in enumerate(blocks):
        if "reasoningContent" in block:
            reasoning = block["reasoningContent"]
            if set(reasoning) not in ({"reasoningText"}, {"redactedContent"}):
                raise ValueError("Invalid Bedrock reasoning block: expected exactly one reasoning variant")
            if (
                not streaming
                and (reasoning_text := reasoning.get("reasoningText"))
                and (text := reasoning_text["text"])
            ):
                observations.append(ModelReasoning(text))
        if "toolUse" in block:
            raw = stream_arguments[index] if stream_arguments is not None else None
            calls.append(_tool_call(block["toolUse"], operation, raw))

    preserve_blocks = "reasoningContent" in content_kinds and _can_replay_reasoning_content(content_kinds, has_calls)
    if preserve_blocks and not blocks_complete:
        raise ValueError("Incomplete Bedrock ConverseStream response: missing content block data")
    text_message = _response_message(blocks, streaming=streaming)
    tool_calls = ToolCallsEvent(calls)
    if not preserve_blocks:
        return ModelResponse(
            message=text_message,
            tool_calls=tool_calls,
            usage=usage,
            model=model,
            provider="bedrock",
            finish_reason=stop_reason,
        ), observations
    if calls:
        if _is_claude_model(model):
            _require_signed_tool_reasoning(blocks)
        for call in calls:
            # Keep the obligation when the executor copies the call for handoff.
            call.vendor_metadata["bedrock_requires_reasoning_replay"] = True
    return BedrockReasoningResponse(
        message=text_message,
        tool_calls=tool_calls,
        usage=usage,
        model=model,
        provider="bedrock",
        finish_reason=stop_reason,
        replay_blocks=list(blocks),
        request_fingerprint=request_fingerprint,
        replay_fingerprint=_replay_fingerprint(blocks),
    ), observations


def _response_message(
    blocks: Sequence["ContentBlockOutputTypeDef"], *, streaming: bool
) -> ModelMessage | MultipartModelMessage | None:
    parts = [text for block in blocks if (text := block.get("text")) is not None]
    if any("reasoningContent" in block for block in blocks):
        # Empty text blocks are significant in a native reasoning turn.
        return MultipartModelMessage(parts) if parts else None
    if streaming:
        text = "".join(parts)
        return ModelMessage(text) if text else None
    parts = [part for part in parts if part]
    return MultipartModelMessage(parts) if parts else None


def _tool_call(tool_use: "ToolUseBlockOutputTypeDef", operation: str, arguments_text: str | None) -> ToolCallEvent:
    tool_input = tool_use.get("input")
    if not isinstance(tool_input, dict):
        raise ValueError(f"Invalid Bedrock {operation} tool input: expected a JSON object")
    try:
        arguments = json.dumps(tool_input, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Bedrock {operation} tool input: expected JSON") from exc
    return ToolCallEvent(id=tool_use["toolUseId"], name=tool_use["name"], arguments=arguments_text or arguments)


def _is_claude_model(model: str) -> bool:
    # Recognize foundation model and system inference profile IDs, including
    # their ARN forms. Opaque resources do not tell us the underlying provider.
    resource, _, model_id = model.rpartition("/")
    if resource and not resource.endswith((":foundation-model", ":inference-profile")):
        return False
    return re.match(r"(?:[a-z0-9-]+\.)?anthropic\.claude(?:[-.]|$)", model_id) is not None


def _require_signed_tool_reasoning(blocks: Sequence["ContentBlockOutputTypeDef"]) -> None:
    if not blocks or "reasoningContent" not in blocks[0]:
        raise ValueError("Invalid Bedrock reasoning tool round: expected a leading reasoning block")
    for block in blocks:
        if "reasoningContent" not in block:
            continue
        reasoning = block["reasoningContent"]
        if "reasoningText" in reasoning and not reasoning["reasoningText"].get("signature"):
            raise ValueError("Invalid Bedrock reasoning tool round: missing reasoning signature")


def _can_replay_reasoning_content(content_kinds: Iterable[str], has_calls: bool) -> bool:
    unsupported = _unsupported_reasoning_content(content_kinds)
    if unsupported and has_calls:
        # A tool round cannot continue with a partial native assistant message.
        raise ValueError(f"Unsupported Bedrock reasoning response content: {', '.join(sorted(unsupported))}")
    return not unsupported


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
