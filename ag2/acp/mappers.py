# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Pure translation between ACP SDK models and AG2 events.

Functions here take the ``acp.schema`` model objects directly (no ``model_dump``
indirection) and dispatch with :func:`isinstance`, so the mapping is checked
against the real SDK types rather than stringly-typed dicts.

Both directions live here:

* **ACP -> AG2** (:func:`map_session_update`, :func:`block_text`, …)
  serves the *client* side — AG2 driving an external CLI agent.
* **AG2 -> ACP** (:func:`prompt_to_inputs`, :func:`event_to_session_update`,
  :func:`history_to_session_updates`) serves the *serving* side —
  :class:`~ag2.acp.agent.ACPAgent` exposing an AG2 agent to an ACP Client.
"""

import base64
import json
import logging
from collections.abc import Sequence
from typing import Any, cast

from acp import schema

from ag2.events import (
    AudioInput,
    BaseEvent,
    DataInput,
    DocumentInput,
    HumanInputRequest,
    ImageInput,
    Input,
    ModelMessageChunk,
    ModelReasoning,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolResultEvent,
    ToolResultsEvent,
    UsageEvent,
    is_nested_tool_event,
)
from ag2.events.input_events import BinaryInput, BinaryType, FileIdInput, UrlInput
from ag2.events.tool_events import BuiltinToolCallEvent, BuiltinToolResultEvent, ToolResult
from ag2.events.types import BinaryResult, HumanMessage, Usage
from ag2.types import SendableMessage

from .events import ACPAvailableCommands, ACPModeChange, ACPPlan, ACPPlanEntry
from .types import ContentBlock, SessionUpdate, ToolCallContent

logger = logging.getLogger(__name__)

# AG2 tool events carry no ACP ``kind`` (read / edit / execute / …), and guessing
# one from a tool's name would be wrong more often than useful.
DEFAULT_TOOL_KIND: "schema.ToolKind" = "other"


def block_text(block: ContentBlock | None) -> str:
    """The text of a single content block, or ``""`` if it carries no text.

    Text, a text resource, a resource link and an image that only names a ``uri``
    all read as text; media with bytes and blob resources do not (see
    :func:`block_to_files`).
    """
    text = _textual_block_text(block)
    if text is not None:
        return text
    uri = _image_uri(block)
    return f"[image] {uri}" if uri else ""


def _image_uri(block: ContentBlock | None) -> str | None:
    """The ``uri`` of an image block that carries no bytes, or ``None`` otherwise.

    Such an image is a link, not a file: it is read as text and never fetched.
    """
    if isinstance(block, schema.ImageContentBlock) and not block.data:
        return block.uri or None
    return None


def _textual_block_text(block: ContentBlock | None) -> str | None:
    """The text a textual block reads as, or ``None`` for a block that is not textual.

    The one place that decides which blocks are text, shared by :func:`block_text`
    and :func:`block_to_input`. Resource *links* are named, never fetched: a URI
    named by a Client is context, not authorization to dereference it.
    """
    if isinstance(block, schema.TextContentBlock):
        return block.text
    if isinstance(block, schema.EmbeddedResourceContentBlock) and isinstance(
        block.resource, schema.TextResourceContents
    ):
        return block.resource.text
    if isinstance(block, schema.ResourceContentBlock):
        label = block.name or block.title or block.uri
        return f"[resource] {label} ({block.uri})"
    return None


def block_to_files(block: ContentBlock | None) -> list[BinaryResult]:
    """Decode a single ``image``/``audio``/blob-resource content block into binary results.

    An image or audio block with empty ``data`` carries no bytes, so it is not a
    file; an image that names a ``uri`` reads as text instead (see :func:`block_text`).
    """
    if isinstance(block, (schema.ImageContentBlock, schema.AudioContentBlock)):
        if not block.data:
            return []
        return [BinaryResult(data=base64.b64decode(block.data), metadata={"mimeType": block.mime_type})]
    blob = _embedded_blob(block)
    if blob is not None:
        data, mime_type = blob
        return [BinaryResult(data=data, metadata={"mimeType": mime_type})]
    return []


def _embedded_blob(block: ContentBlock | None) -> tuple[bytes, str] | None:
    """The bytes and MIME type of an embedded blob resource, or ``None`` for any other block."""
    if isinstance(block, schema.EmbeddedResourceContentBlock) and isinstance(
        block.resource, schema.BlobResourceContents
    ):
        return base64.b64decode(block.resource.blob), block.resource.mime_type or "application/octet-stream"
    return None


def content_blocks_to_files(blocks: list[ContentBlock] | None) -> list[BinaryResult]:
    """Decode the binary content blocks (image, audio, blob resource) into binary results."""
    files: list[BinaryResult] = []
    for b in blocks or ():
        files.extend(block_to_files(b))
    return files


def _tool_call_result(content: list[ToolCallContent] | None, status: "schema.ToolCallStatus | None") -> ToolResult:
    """A tool call's ``content`` list as a result, one part per content item.

    Only ``ContentToolCallContent`` items carry content blocks, and an empty text
    block carries nothing; the status stands in when no item has content. Diffs,
    terminals and session references (a subagent's session id) are skipped.
    """
    parts = [
        part
        for item in (content or ())
        if isinstance(item, schema.ContentToolCallContent)
        and (part := block_to_input(item.content)) is not None
        and not (isinstance(part, TextInput) and not part.content)
    ]
    return ToolResult(parts=parts) if parts else ToolResult(status or "")


def map_usage(usage: schema.Usage) -> Usage:
    """Map the counts from a ``token_usage`` update onto AG2's :class:`Usage`.

    Since SDK 1.2, ``inputTokens`` includes the cache and ``outputTokens``
    includes reasoning, as in ADR 0036. Only ``totalTokens`` is required.
    """
    # An agent can report just the parts. Count at least those known tokens
    # before summing calls, so cached input cannot exceed the combined input.
    cached = (usage.cached_read_tokens or 0) + (usage.cached_write_tokens or 0)
    prompt = max(usage.input_tokens or 0, cached) if cached else usage.input_tokens
    thinking = usage.thought_tokens
    completion = max(usage.output_tokens or 0, thinking) if thinking else usage.output_tokens
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=max(usage.total_tokens, (prompt or 0) + (completion or 0)),
        cache_read_input_tokens=usage.cached_read_tokens,
        cache_creation_input_tokens=usage.cached_write_tokens,
        thinking_tokens=thinking,
    )


def map_session_update(update: SessionUpdate) -> BaseEvent | None:
    """Translate one ACP ``session/update`` into an AG2 event.

    Returns ``None`` for variants with no meaningful AG2 representation
    (``user_message_chunk``, ``usage_update``, ``session_info_update``,
    ``config_option_update``, a ``markdown`` plan update). The client collects
    ``token_usage`` separately for the turn's model response.

    ``prompt_suggestions_update``, ``cursor_update``, ``subagent_update``,
    ``session_message`` and ``session_message_chunk`` also return ``None``. An
    Agent sends them only to a Client that advertised the matching capability,
    and AG2 advertises none of them.
    """
    if isinstance(update, schema.AgentMessageChunk):
        return ModelMessageChunk(block_text(update.content))

    if isinstance(update, schema.AgentThoughtChunk):
        return ModelReasoning(block_text(update.content))

    if isinstance(update, schema.ToolCallStart):
        return BuiltinToolCallEvent(
            id=update.tool_call_id,
            name=update.title or "tool",
            arguments=json.dumps(update.raw_input or {}),
        )

    if isinstance(update, schema.ToolCallProgress):
        return BuiltinToolResultEvent(
            parent_id=update.tool_call_id,
            name=update.title,
            result=_tool_call_result(update.content, update.status),
        )

    if isinstance(update, schema.AgentPlanUpdate):
        return _plan(update.entries)

    # Incremental plan updates: only the ``items`` payload carries plan entries;
    # ``markdown`` carries the plan as raw markdown and has no ACPPlan
    # equivalent, so it falls through to the debug log below.
    if isinstance(update, schema.AgentPlanContentUpdate) and isinstance(update.plan, schema.PlanUpdateItems):
        return _plan(update.plan.entries)

    if isinstance(update, schema.CurrentModeUpdate):
        return ACPModeChange(mode_id=update.current_mode_id)

    if isinstance(update, schema.AvailableCommandsUpdate):
        return ACPAvailableCommands(commands=[c.name for c in update.available_commands])

    # Neither a session snapshot nor a turn's token counts are standalone events.
    if not isinstance(update, schema.UsageUpdate | schema.SessionUpdateTokenUsage):
        logger.debug("no AG2 event for ACP session update %r; ignored", getattr(update, "session_update", update))
    return None


def _plan(entries: "Sequence[schema.PlanEntry]") -> ACPPlan:
    return ACPPlan(entries=[ACPPlanEntry(content=e.content, status=e.status, priority=e.priority) for e in entries])


def block_to_input(block: ContentBlock) -> Input | None:
    """Translate one ACP prompt content block into an AG2 input.

    Returns ``None`` for a block this version has no AG2 representation for —
    the caller decides whether to drop it or fail.

    Resource *links* are deliberately not fetched: a URI named by a Client is
    context, not authorization to dereference it. The link is passed through as
    text so the model can see it was referenced.
    """
    text = _textual_block_text(block)
    if text is not None:
        return TextInput(text)

    if isinstance(block, schema.ImageContentBlock):
        if block.data:
            return ImageInput(data=base64.b64decode(block.data), media_type=cast(Any, block.mime_type))
        uri = _image_uri(block)
        return ImageInput(uri) if uri else None

    if isinstance(block, schema.AudioContentBlock):
        if not block.data:
            return None
        return AudioInput(data=base64.b64decode(block.data), media_type=cast(Any, block.mime_type))

    blob = _embedded_blob(block)
    if blob is not None:
        # A blob the Client inlined — its bytes travelled with the prompt, so
        # using them reads nothing from the host filesystem.
        data, mime_type = blob
        return DocumentInput(data=data, media_type=cast(Any, mime_type))

    return None


def prompt_to_inputs(blocks: "Sequence[ContentBlock]") -> list[Input]:
    """Translate an ACP ``session/prompt`` payload into AG2 inputs, in order.

    Blocks with no AG2 equivalent are logged and skipped rather than failing the
    turn — a Client sending one richer block should not lose the rest of its
    prompt.
    """
    inputs: list[Input] = []
    for block in blocks:
        mapped = block_to_input(block)
        if mapped is None:
            logger.debug("no AG2 input for ACP content block %r; skipped", getattr(block, "type", block))
            continue
        inputs.append(mapped)
    return inputs


def input_to_prompt_block(part: Input, capabilities: "schema.PromptCapabilities | None") -> ContentBlock:
    """Translate one AG2 input into the ACP block a ``session/prompt`` carries.

    ACP lets a Client send only the content the Agent advertised in
    ``initialize``: text and resource links always, image, audio and embedded
    resources only when the matching capability is on (``capabilities`` is
    ``None`` when the Agent advertised none). A part the Agent cannot take is
    *named* rather than dropped, the way :func:`tool_result_text` names binary
    parts, so the model still learns it was sent something.

    A URL travels as a resource link, which every Agent accepts, and is not
    fetched here. A pre-uploaded file id has no ACP form and is named.
    """
    caps = capabilities or schema.PromptCapabilities()
    if isinstance(part, BinaryInput):
        if (part.kind is BinaryType.IMAGE and caps.image) or (part.kind is BinaryType.AUDIO and caps.audio):
            return input_to_block(part)
        if part.kind is BinaryType.DOCUMENT and caps.embedded_context:
            name = str(part.vendor_metadata.get("filename") or "document")
            return schema.EmbeddedResourceContentBlock(
                type="resource",
                resource=schema.BlobResourceContents(
                    blob=base64.b64encode(part.data).decode(), mime_type=str(part.media_type), uri=f"attachment:{name}"
                ),
            )
        logger.warning("ACP agent did not advertise %s prompts; sent a placeholder", part.kind.value)
        return text_block(f"[{part.kind.value}]")
    if isinstance(part, UrlInput):
        return schema.ResourceContentBlock(type="resource_link", name=part.url, uri=part.url)
    return input_to_block(part)


def event_to_session_update(event: BaseEvent, *, stream_thoughts: bool = False) -> SessionUpdate | None:
    """Translate one AG2 event into an ACP ``session/update``.

    Returns ``None`` for events with no ACP equivalent, so the caller can drop
    them without a branch per event type.

    ``stream_thoughts`` gates :class:`ModelReasoning`. Reasoning is internal by
    default and an ACP Client may be an external audience, so exposing it is an
    explicit opt-in rather than a side effect of connecting.

    The final :class:`~ag2.events.ModelResponse` is intentionally *not* mapped:
    its text was already delivered chunk by chunk, and re-sending it would show
    the reply twice.
    """
    # ACP has no parent provenance: a client would replay a host observation
    # as a new conversational builtin call or result.
    if is_nested_tool_event(event):
        return None
    if isinstance(event, UsageEvent):
        return _token_usage_update(event)

    if isinstance(event, ModelMessageChunk):
        return schema.AgentMessageChunk(content=text_block(event.content))

    if isinstance(event, ModelReasoning):
        return schema.AgentThoughtChunk(content=text_block(event.content)) if stream_thoughts else None

    if isinstance(event, ToolResultEvent):
        return _tool_result_update(event)

    if isinstance(event, ToolCallEvent):
        return _tool_call_start(event)

    return None


def _token_count(value: float | None) -> int | None:
    # AG2 allows floats; ACP accepts only non-negative whole token counts.
    if value is None or value < 0 or not float(value).is_integer():
        return None
    return int(value)


def _token_usage_update(event: UsageEvent) -> schema.SessionUpdateTokenUsage | None:
    usage = event.usage
    prompt = _token_count(usage.prompt_tokens)
    completion = _token_count(usage.completion_tokens)
    total = _token_count(usage.total_tokens)
    if total is None:
        if prompt is None or completion is None:
            return None  # ACP requires a total. A single part isn't enough to infer one.
        total = prompt + completion

    total = max(total, (prompt or 0) + (completion or 0))
    # A breakdown is optional, not evidence of additional spend. Reject only
    # the inconsistent side when its parent (or the remaining total) is known.
    read = _token_count(usage.cache_read_input_tokens)
    write = _token_count(usage.cache_creation_input_tokens)
    thinking = _token_count(usage.thinking_tokens)
    if (read or 0) + (write or 0) > (prompt if prompt is not None else total - (completion or 0)):
        read = write = None
    if (thinking or 0) > (completion if completion is not None else total - (prompt or 0)):
        thinking = None
    if prompt is None and completion is None and (read or 0) + (write or 0) + (thinking or 0) > total:
        read = write = thinking = None  # Neither breakdown can be trusted over the other.

    # ACP requires the two parts to sum to the total when both are present.
    if prompt is not None and completion is not None and total > prompt + completion:
        prompt = completion = None

    return schema.SessionUpdateTokenUsage(
        model=event.model,
        usage=schema.Usage(
            total_tokens=total,
            input_tokens=prompt,
            output_tokens=completion,
            cached_read_tokens=read,
            cached_write_tokens=write,
            thought_tokens=thinking,
        ),
    )


def _tool_call_start(event: ToolCallEvent) -> SessionUpdate:
    return schema.ToolCallStart(
        tool_call_id=event.id,
        title=event.name,
        kind=DEFAULT_TOOL_KIND,
        status="in_progress",
        raw_input=event.serialized_arguments,
    )


def _tool_result_update(event: ToolResultEvent) -> SessionUpdate:
    # ToolErrorEvent subclasses ToolResultEvent, so it must be tested first.
    if isinstance(event, ToolErrorEvent):
        return schema.ToolCallProgress(
            tool_call_id=event.parent_id,
            title=event.name,
            status="failed",
            content=[_text_tool_content(str(event.error))],
        )
    return schema.ToolCallProgress(
        tool_call_id=event.parent_id,
        title=event.name,
        status="completed",
        content=[_text_tool_content(tool_result_text(event.result))],
    )


def text_block(text: str) -> schema.TextContentBlock:
    """A plain ACP text content block."""
    return schema.TextContentBlock(type="text", text=text)


def _text_tool_content(text: str) -> schema.ContentToolCallContent:
    return schema.ContentToolCallContent(type="content", content=text_block(text))


def input_to_block(part: Input) -> ContentBlock:
    """The inverse of :func:`block_to_input`, for replaying a stored user turn.

    Text and data render as text; image and audio bytes go back out as the
    blocks they arrived in. Anything else — a document blob, a URL, a file id —
    is *named* rather than reproduced, the way :func:`tool_result_text` treats
    binary parts: the Client is being reminded what it sent, not re-sent it.
    """
    if isinstance(part, TextInput):
        return text_block(part.content)
    if isinstance(part, DataInput):
        return text_block(_render_data(part.data))
    if isinstance(part, BinaryInput):
        data = base64.b64encode(part.data).decode()
        if part.kind is BinaryType.IMAGE:
            return schema.ImageContentBlock(type="image", data=data, mime_type=str(part.media_type))
        if part.kind is BinaryType.AUDIO:
            return schema.AudioContentBlock(type="audio", data=data, mime_type=str(part.media_type))
        return text_block(f"[{part.kind.value}]")
    if isinstance(part, UrlInput):
        return text_block(f"[{part.kind.value}] {part.url}")
    if isinstance(part, FileIdInput):
        return text_block(f"[file] {part.filename or part.file_id}")
    return text_block(f"[{getattr(part, 'kind', 'input')}]")


def history_to_session_updates(events: "Sequence[BaseEvent]", *, session_id: str) -> list[SessionUpdate]:
    """Retell a session's stored history as the ``session/update``s of a ``session/load``.

    ACP has an Agent replay the whole conversation before it answers
    ``session/load``, in the same notifications a live turn sends. Storage does
    not hold what the live turn sent, though; it holds what the agent loop
    persisted, and the two differ in three ways bridged here:

    * Text goes out live as transient ``ModelMessageChunk``s that are never
      stored; the stored ``ModelResponse`` carries the whole message. Replay
      emits one ``agent_message_chunk`` per response that has one.
    * A user turn is never sent live at all — the Client typed it. Replay emits
      it as ``user_message_chunk``s, one per input part, because a cold Client
      has nothing else to show for its own side of the conversation.
    * A tool call is persisted up to three times (inside the ``ModelResponse``,
      as the ``ToolCallsEvent`` the loop emits, as the loose ``ToolCallEvent``
      the executor sends) and its result twice (loose, and inside the
      ``ToolResultsEvent`` a finished or repaired batch is folded into). Replay
      starts each call once and settles it once, at whichever record it meets
      first, and never settles a call it did not start.

    Every chunk carries a ``message_id`` so a Client can group chunks into
    messages. Ids count per role from the start of the history, so replaying
    the same history twice yields the same ids.

    Within a response the text comes before its tool calls — the order a live
    turn streams them. Not replayed: ``UsageEvent`` (telemetry), a compaction
    summary (not a message the Client ever saw), and anything else with no ACP
    counterpart.
    """
    updates: list[SessionUpdate] = []
    started: set[str] = set()
    settled: set[str] = set()
    user_turns = agent_turns = 0

    def start(call: ToolCallEvent) -> None:
        if call.id not in started:
            started.add(call.id)
            updates.append(_tool_call_start(call))

    def settle(result: ToolResultEvent) -> None:
        if result.parent_id in started and result.parent_id not in settled:
            settled.add(result.parent_id)
            updates.append(_tool_result_update(result))

    for event in events:
        if is_nested_tool_event(event):
            continue
        if isinstance(event, ModelRequest):
            user_turns += 1
            message_id = f"{session_id}:u{user_turns}"
            for part in event.parts:
                updates.append(
                    schema.UserMessageChunk(
                        session_update="user_message_chunk", message_id=message_id, content=input_to_block(part)
                    )
                )
        elif isinstance(event, ModelResponse):
            if event.message is not None and event.message.content:
                agent_turns += 1
                updates.append(
                    schema.AgentMessageChunk(
                        session_update="agent_message_chunk",
                        message_id=f"{session_id}:a{agent_turns}",
                        content=text_block(event.message.content),
                    )
                )
            for call in event.tool_calls.calls:
                start(call)
        elif isinstance(event, ToolCallsEvent):
            for call in event.calls:
                start(call)
        elif isinstance(event, ToolCallEvent):
            start(event)
        elif isinstance(event, ToolResultsEvent):
            for result in event.results:
                settle(result)
        elif isinstance(event, ToolResultEvent):
            settle(event)
        elif isinstance(event, HumanInputRequest):
            agent_turns += 1
            updates.append(
                schema.AgentMessageChunk(
                    session_update="agent_message_chunk",
                    message_id=f"{session_id}:a{agent_turns}",
                    content=text_block(event.content),
                )
            )
        elif isinstance(event, HumanMessage):
            user_turns += 1
            updates.append(
                schema.UserMessageChunk(
                    session_update="user_message_chunk",
                    message_id=f"{session_id}:u{user_turns}",
                    content=text_block(event.content),
                )
            )
    return updates


def tool_result_text(result: ToolResult) -> str:
    """Flatten a tool result's parts into the text ACP carries in ``content``.

    A tool returning a non-string (an ``int``, a ``dict``) is coerced by AG2 into
    a :class:`DataInput`, so rendering only :class:`TextInput` would reduce every
    such result to a placeholder. Binary parts *do* get a placeholder — their
    bytes have no faithful text form and must not be smuggled into a text block.
    """
    pieces: list[str] = []
    for part in result.parts:
        if isinstance(part, TextInput):
            pieces.append(part.content)
        elif isinstance(part, DataInput):
            pieces.append(_render_data(part.data))
        else:
            pieces.append(f"[{getattr(part, 'kind', 'binary')}]")
    return "".join(pieces)


def _render_data(data: SendableMessage) -> str:
    """Render a ``DataInput`` payload as text, preferring JSON for structures."""
    if isinstance(data, str):
        return data
    try:
        return json.dumps(data)
    except (TypeError, ValueError):
        return str(data)
