# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from base64 import b64decode
from copy import copy
from typing import Any, TypeAlias, assert_never

from anthropic.types import (
    Base64PDFSource,
    BashCodeExecutionResultBlock,
    BashCodeExecutionToolResultBlock,
    BashCodeExecutionToolResultError,
    CacheMissPreviousMessageNotFound,
    CacheMissUnavailable,
    CodeExecutionResultBlock,
    CodeExecutionToolResultBlock,
    CodeExecutionToolResultError,
    ContainerUploadBlock,
    ContentBlock,
    Diagnostics,
    EncryptedCodeExecutionResultBlock,
    PlainTextSource,
    RedactedThinkingBlock,
    ServerToolUseBlock,
    TextBlock,
    TextEditorCodeExecutionCreateResultBlock,
    TextEditorCodeExecutionStrReplaceResultBlock,
    TextEditorCodeExecutionToolResultBlock,
    TextEditorCodeExecutionToolResultError,
    TextEditorCodeExecutionViewResultBlock,
    ThinkingBlock,
    ToolSearchToolResultBlock,
    ToolSearchToolResultError,
    ToolSearchToolSearchResultBlock,
    ToolUseBlock,
    WebFetchBlock,
    WebFetchToolResultBlock,
    WebFetchToolResultErrorBlock,
    WebSearchResultBlock,
    WebSearchToolResultBlock,
    WebSearchToolResultError,
)

from ag2.events import (
    BaseEvent,
    BinaryInput,
    BinaryType,
    BuiltinToolCallEvent,
    BuiltinToolResultEvent,
    Field,
    FileIdInput,
    Input,
    ModelResponse,
    ProviderReplay,
    TextInput,
    ToolResult,
    UrlInput,
)
from ag2.tools.builtin.code_execution import CODE_EXECUTION_TOOL_NAME
from ag2.tools.builtin.tool_search import TOOL_SEARCH_TOOL_NAME
from ag2.tools.builtin.web_fetch import WEB_FETCH_TOOL_NAME
from ag2.tools.builtin.web_search import WEB_SEARCH_TOOL_NAME

AnthropicServerToolResultBlockType: TypeAlias = (
    WebSearchToolResultBlock
    | WebFetchToolResultBlock
    | CodeExecutionToolResultBlock
    | BashCodeExecutionToolResultBlock
    | TextEditorCodeExecutionToolResultBlock
    | ToolSearchToolResultBlock
)


def decode_tool_input(raw: str) -> dict[str, object] | None:
    try:
        value: object = json.loads(raw or "{}")
    except (ValueError, RecursionError):
        return None
    # JSON object keys are always strings; arrays and primitives are not tool input.
    return value if isinstance(value, dict) else None


class AnthropicModelResponse(ModelResponse):
    """Anthropic response that owns its ordered, provider-native replay blocks."""

    replay_blocks: list[ContentBlock] = Field(default_factory=list, compare=False, repr=False)
    # Earlier ``pause_turn`` slices don't contribute to ``message``.
    replay_pause_block_count: int = Field(default=0, compare=False, repr=False)
    # The original normalized text, before middleware can rewrite ``message``.
    replay_text: str | None = Field(default=None, compare=False, repr=False)

    def blocks_for_replay(self) -> list[ContentBlock]:
        """Apply edits to final prose without changing signed blocks or pause slices."""
        text = self.content
        if not self.replay_blocks or text == self.replay_text:
            return self.replay_blocks

        blocks = self.replay_blocks[: self.replay_pause_block_count]
        final = self.replay_blocks[self.replay_pause_block_count :]
        replacement_at = None
        for block in final:
            if isinstance(block, TextBlock):
                if replacement_at is None:
                    replacement_at = len(blocks)
            else:
                blocks.append(block)
        if text:
            if replacement_at is None:
                replacement_at = next(
                    (i for i in range(self.replay_pause_block_count, len(blocks)) if blocks[i].type == "tool_use"),
                    len(blocks),
                )
            blocks.insert(replacement_at, TextBlock(type="text", text=text))
        return blocks

    def to_dict(self) -> dict[str, Any]:
        if not self.replay_blocks:
            return super().to_dict()
        # JSONL must not retain prose or tool inputs that middleware removed.
        # Build a snapshot without mutating the response held by subscribers.
        calls_by_id = {call.id: call for call in self.tool_calls.calls}
        blocks: list[ContentBlock] = []
        pause_count = 0
        for index, block in enumerate(self.blocks_for_replay()):
            if isinstance(block, ToolUseBlock):
                call = calls_by_id.get(block.id)
                if call is None:
                    continue
                block = block.model_copy(update={"input": decode_tool_input(call.arguments) or {}, "name": call.name})
            blocks.append(block)
            if index < self.replay_pause_block_count:
                pause_count += 1
        snapshot = copy(self)
        snapshot.replay_blocks = blocks
        snapshot.replay_pause_block_count = pause_count
        snapshot.replay_text = snapshot.content
        return BaseEvent.to_dict(snapshot)


class AnthropicAssistantEvent(BaseEvent):
    """Decode old split snapshots without letting them anchor another response."""

    __conversational__ = False

    blocks: list[ContentBlock] = Field(repr=False)
    response_id: str | None = None
    replay_id: str | None = Field(default=None, compare=False, repr=False)


class AnthropicThinkingEvent(BaseEvent, ProviderReplay):
    """Legacy signed thinking block retained for histories saved by older clients."""

    __replay_role__ = "anchor"

    block: ThinkingBlock = Field(repr=False)


class AnthropicRedactedThinkingEvent(BaseEvent, ProviderReplay):
    """Safety-redacted thinking, opaque and encrypted.

    Legacy records replay this anchor unchanged. New observations carry the
    block for subscribers, but only the whole response snapshot is replayed.
    """

    __replay_role__ = "anchor"

    block: RedactedThinkingBlock = Field(repr=False)
    observation_only: bool = Field(default=False, compare=False, repr=False)


class AnthropicContainerUploadEvent(BaseEvent):
    """A file the code-execution container produced.

    Recorded so the ``file_id`` survives, never replayed: the API answers 400
    "'container_upload' blocks are not permitted within assistant turns".
    """

    __conversational__ = False

    block: ContainerUploadBlock = Field(repr=False)

    @property
    def file_id(self) -> str:
        return self.block.file_id


class AnthropicServerToolCallEvent(BuiltinToolCallEvent):
    """Server tool observation; older records can also supply standalone replay.

    ``observation_only`` skips standalone replay. New calls are recorded as
    observations but their replay data belongs to the provider response.
    """

    block: ServerToolUseBlock = Field(repr=False)
    observation_only: bool = Field(default=False, compare=False, repr=False)

    @classmethod
    def from_block(
        cls, block: ServerToolUseBlock, *, observation_only: bool = False
    ) -> "AnthropicServerToolCallEvent | None":
        match block.name:
            case "web_search":
                name = WEB_SEARCH_TOOL_NAME
            case "web_fetch":
                name = WEB_FETCH_TOOL_NAME
            case "code_execution" | "bash_code_execution" | "text_editor_code_execution":
                name = CODE_EXECUTION_TOOL_NAME
            case "tool_search_tool_regex" | "tool_search_tool_bm25":
                name = TOOL_SEARCH_TOOL_NAME
            case _:
                return None
        return cls(
            id=block.id,
            name=name,
            arguments=json.dumps(block.input),
            block=block,
            observation_only=observation_only,
        )


class AnthropicServerToolResultEvent(BuiltinToolResultEvent):
    block: AnthropicServerToolResultBlockType = Field(repr=False)
    observation_only: bool = Field(default=False, compare=False, repr=False)

    @classmethod
    def from_block(
        cls, block: AnthropicServerToolResultBlockType, *, observation_only: bool = False
    ) -> "AnthropicServerToolResultEvent":
        name: str
        parts: list[Input] = []
        metadata: dict[str, Any] = {}

        if isinstance(block, WebSearchToolResultBlock):
            name = WEB_SEARCH_TOOL_NAME
            search_result = block.content
            if isinstance(search_result, WebSearchToolResultError):
                parts = [TextInput(f"{search_result.type}: {search_result.error_code}")]
                metadata = {"error": True, "error_code": search_result.error_code, "type": search_result.type}
            else:
                parts = [
                    UrlInput(
                        r.url,
                        kind=BinaryType.BINARY,
                        metadata={"title": r.title, "page_age": r.page_age},
                    )
                    for r in search_result
                    if isinstance(r, WebSearchResultBlock)
                ]
                metadata = {"count": len(search_result)}

        elif isinstance(block, WebFetchToolResultBlock):
            name = WEB_FETCH_TOOL_NAME
            fetch_result = block.content
            if isinstance(fetch_result, WebFetchToolResultErrorBlock):
                parts = [TextInput(f"{fetch_result.type}: {fetch_result.error_code}")]
                metadata = {"error": True, "error_code": fetch_result.error_code, "type": fetch_result.type}
            elif isinstance(fetch_result, WebFetchBlock):
                document = fetch_result.content
                source = document.source
                parts = [UrlInput(fetch_result.url, kind=BinaryType.BINARY)]
                if isinstance(source, Base64PDFSource):
                    parts.append(
                        BinaryInput(b64decode(source.data), media_type="application/pdf", kind=BinaryType.DOCUMENT)
                    )
                elif isinstance(source, PlainTextSource):
                    parts.append(TextInput(source.data))
                metadata = {"retrieved_at": fetch_result.retrieved_at, "title": document.title}

        elif isinstance(block, (CodeExecutionToolResultBlock, BashCodeExecutionToolResultBlock)):
            name = CODE_EXECUTION_TOOL_NAME
            exec_result = block.content
            if isinstance(exec_result, (CodeExecutionToolResultError, BashCodeExecutionToolResultError)):
                parts = [TextInput(f"{exec_result.type}: {exec_result.error_code}")]
                metadata = {"error": True, "error_code": exec_result.error_code, "type": exec_result.type}
            elif isinstance(exec_result, EncryptedCodeExecutionResultBlock):
                parts = [FileIdInput(o.file_id) for o in exec_result.content]
                metadata = {"return_code": exec_result.return_code, "encrypted": True}
            elif isinstance(exec_result, (CodeExecutionResultBlock, BashCodeExecutionResultBlock)):
                if exec_result.stdout:
                    parts.append(TextInput(exec_result.stdout))
                if exec_result.stderr:
                    parts.append(TextInput(exec_result.stderr))
                parts.extend(FileIdInput(o.file_id) for o in exec_result.content)
                metadata = {"return_code": exec_result.return_code}

        elif isinstance(block, TextEditorCodeExecutionToolResultBlock):
            name = CODE_EXECUTION_TOOL_NAME
            edit_result = block.content
            if isinstance(edit_result, TextEditorCodeExecutionToolResultError):
                text = f"{edit_result.type}: {edit_result.error_code}"
                if edit_result.error_message:
                    text = f"{text}: {edit_result.error_message}"
                parts = [TextInput(text)]
                metadata = {
                    "error": True,
                    "error_code": edit_result.error_code,
                    "error_message": edit_result.error_message,
                    "type": edit_result.type,
                }
            elif isinstance(edit_result, TextEditorCodeExecutionViewResultBlock):
                parts = [TextInput(edit_result.content)]
                metadata = {
                    "file_type": edit_result.file_type,
                    "num_lines": edit_result.num_lines,
                    "start_line": edit_result.start_line,
                    "total_lines": edit_result.total_lines,
                }
            elif isinstance(edit_result, TextEditorCodeExecutionCreateResultBlock):
                metadata = {"is_file_update": edit_result.is_file_update}
            elif isinstance(edit_result, TextEditorCodeExecutionStrReplaceResultBlock):
                if edit_result.lines is not None:
                    parts = [TextInput("\n".join(edit_result.lines))]
                metadata = {
                    "new_lines": edit_result.new_lines,
                    "new_start": edit_result.new_start,
                    "old_lines": edit_result.old_lines,
                    "old_start": edit_result.old_start,
                }

        elif isinstance(block, ToolSearchToolResultBlock):
            name = TOOL_SEARCH_TOOL_NAME
            tool_search_result = block.content
            if isinstance(tool_search_result, ToolSearchToolResultError):
                parts = [TextInput(f"{tool_search_result.type}: {tool_search_result.error_code}")]
                metadata = {"error": True, "error_code": tool_search_result.error_code, "type": tool_search_result.type}
            elif isinstance(tool_search_result, ToolSearchToolSearchResultBlock):
                references = [ref.tool_name for ref in tool_search_result.tool_references]
                parts = [TextInput(", ".join(references))] if references else []
                metadata = {"tool_references": references}

        else:
            assert_never(block)

        return cls(
            parent_id=block.tool_use_id,
            name=name,
            result=ToolResult(parts=parts, metadata=metadata),
            block=block,
            observation_only=observation_only,
        )


class AnthropicRedactedThinkingObservation(BaseEvent):
    """Live redacted thinking; unlike legacy blocks, it cannot anchor replay."""

    __conversational__ = False

    block: RedactedThinkingBlock = Field(repr=False)


class AnthropicServerToolCallObservation(AnthropicServerToolCallEvent):
    """Live server-tool call; the completed response owns its replay block."""

    __conversational__ = False


class AnthropicServerToolResultObservation(AnthropicServerToolResultEvent):
    """Live server-tool result; the completed response owns its replay block."""

    __conversational__ = False


class AnthropicCacheDiagnostics(BaseEvent):
    """Why the API could not reuse the cached prefix of the previous request.

    Transient: a fact about a single request, and never part of the reply. The token
    count is an estimate about a counterfactual, which is why it is here rather than
    in :class:`~ag2.events.Usage`.
    """

    __transient__ = True

    reason: str = Field(kw_only=False)
    """``model_changed``, ``system_changed``, ``tools_changed``, ``messages_changed``,
    ``previous_message_not_found`` or ``unavailable``, typed as ``str`` so a later
    addition is reported rather than read as one of these."""

    cache_missed_input_tokens: int | None = None
    """Estimated input tokens that would have been read from cache had the prefix matched."""

    previous_message_id: str | None = None
    """The message this one was compared against."""

    @classmethod
    def from_message(
        cls,
        diagnostics: Diagnostics | None,
        *,
        previous_message_id: str | None = None,
    ) -> "AnthropicCacheDiagnostics | None":
        """Read the miss reason off `diagnostics`, or ``None`` while there is nothing to report.

        ``None`` covers both a response without diagnostics and one whose comparison is still
        pending; neither is a cache hit, so neither produces an event.
        """
        reason = diagnostics.cache_miss_reason if diagnostics else None
        if reason is None:
            return None

        # These two reasons carry no estimate: there was nothing to compare against.
        tokens = (
            None
            if isinstance(reason, (CacheMissPreviousMessageNotFound, CacheMissUnavailable))
            else reason.cache_missed_input_tokens
        )
        return cls(
            reason.type,
            cache_missed_input_tokens=tokens,
            previous_message_id=previous_message_id,
        )
