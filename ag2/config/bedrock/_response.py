# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from ag2.events import (
    ModelMessage,
    ModelMessageChunk,
    ModelReasoning,
    ModelResponse,
    MultipartModelMessage,
    ToolCallEvent,
    ToolCallsEvent,
    Usage,
)

from .events import BedrockReasoningResponse, _replay_fingerprint, _unsupported_reasoning_content
from .mappers import normalize_usage

if TYPE_CHECKING:
    from types_aiobotocore_bedrock_runtime.type_defs import (
        ContentBlockDeltaTypeDef,
        ContentBlockUnionTypeDef,
        ConverseResponseTypeDef,
        ConverseStreamOutputTypeDef,
        ReasoningContentBlockDeltaTypeDef,
        ReasoningContentBlockOutputTypeDef,
        ReasoningTextBlockTypeDef,
        ToolUseBlockOutputTypeDef,
        ToolUseBlockStartTypeDef,
        ToolUseBlockTypeDef,
    )


@dataclass(slots=True)
class _CompletedResponse:
    message: ModelMessage | MultipartModelMessage | None
    calls: list[ToolCallEvent]
    usage: Usage
    finish_reason: str | None
    replay_blocks: "list[ContentBlockUnionTypeDef] | None"
    reasoning_chunks: list[str] = field(default_factory=list)

    def to_model_response(self, model: str, request_fingerprint: str) -> ModelResponse:
        replay_blocks = self.replay_blocks
        if self.calls and replay_blocks is not None:
            if _is_claude_model(model):
                _require_signed_tool_reasoning(replay_blocks)
            # Keep the replay requirement when the executor copies the call for handoff.
            for call in self.calls:
                call.vendor_metadata["bedrock_requires_reasoning_replay"] = True
        response_type = ModelResponse if replay_blocks is None else BedrockReasoningResponse
        result = response_type(
            message=self.message,
            tool_calls=ToolCallsEvent(self.calls),
            usage=self.usage,
            # Converse does not echo the model back — report the configured id.
            model=model,
            provider="bedrock",
            finish_reason=self.finish_reason,
        )
        if isinstance(result, BedrockReasoningResponse):
            result.replay_blocks = replay_blocks
            result.request_fingerprint = request_fingerprint
            result.replay_fingerprint = _replay_fingerprint(replay_blocks)
        return result


def _read_completion(response: "ConverseResponseTypeDef") -> _CompletedResponse:
    output = response.get("output")
    message = output.get("message") if output is not None else None
    content_blocks = message["content"] if message is not None else []
    finish_reason = response.get("stopReason")
    _require_tool_stop_reason(finish_reason, any("toolUse" in block for block in content_blocks), "Converse")

    text_parts: list[str] = []
    reasoning_chunks: list[str] = []
    calls: list[ToolCallEvent] = []
    has_reasoning = False
    for block in content_blocks:
        if "reasoningContent" in block:
            reasoning = block["reasoningContent"]
            if set(reasoning) not in ({"reasoningText"}, {"redactedContent"}):
                raise ValueError("Invalid Bedrock reasoning block: expected exactly one reasoning variant")
            if (reasoning_text := reasoning.get("reasoningText")) and reasoning_text["text"]:
                reasoning_chunks.append(reasoning_text["text"])
            has_reasoning = True
        if (text := block.get("text")) is not None:
            text_parts.append(text)
        if "toolUse" in block:
            calls.append(_tool_call(block["toolUse"], "Converse"))

    can_replay = has_reasoning and _can_replay_reasoning_content(
        (kind for block in content_blocks for kind in block), has_calls=bool(calls)
    )
    if not has_reasoning:
        text_parts = [text for text in text_parts if text]
    return _CompletedResponse(
        message=MultipartModelMessage(text_parts) if text_parts else None,
        calls=calls,
        usage=normalize_usage(response.get("usage")),
        finish_reason=finish_reason,
        replay_blocks=list(content_blocks) if can_replay else None,
        reasoning_chunks=reasoning_chunks,
    )


@dataclass(slots=True)
class _ReasoningAccumulator:
    text: str | None = None
    signature: str | None = None
    redacted_content: bytes | None = None

    def add(self, delta: "ReasoningContentBlockDeltaTypeDef") -> None:
        if (text := delta.get("text")) is not None:
            self.text = (self.text or "") + text
        if (signature := delta.get("signature")) is not None:
            self.signature = (self.signature or "") + signature
        if (redacted := delta.get("redactedContent")) is not None:
            self.redacted_content = (self.redacted_content or b"") + redacted

    def to_block(self) -> "ReasoningContentBlockOutputTypeDef | None":
        if self.redacted_content is not None:
            if self.text is not None or self.signature is not None:
                raise ValueError("Invalid Bedrock reasoning block: mixed redacted content and reasoning text")
            return {"redactedContent": self.redacted_content}
        if self.text is None and self.signature is None:
            return None
        reasoning: ReasoningTextBlockTypeDef = {"text": self.text or ""}
        if self.signature is not None:
            reasoning["signature"] = self.signature
        return {"reasoningText": reasoning}


@dataclass(slots=True)
class _ToolUseAccumulator:
    start: "ToolUseBlockStartTypeDef"
    arguments: str = ""

    def finish(self) -> "tuple[ToolUseBlockTypeDef, ToolCallEvent]":
        arguments = self.arguments or "{}"
        try:
            tool_input = json.loads(arguments)
        except ValueError as exc:
            raise ValueError("Invalid Bedrock ConverseStream tool input: expected JSON") from exc
        block: ToolUseBlockTypeDef = {
            "toolUseId": self.start["toolUseId"],
            "name": self.start["name"],
            "input": tool_input,
        }
        if (tool_use_type := self.start.get("type")) is not None:
            block["type"] = tool_use_type
        return block, _tool_call(block, "ConverseStream", arguments_text=arguments)


@dataclass(slots=True)
class _BlockSlot:
    closed: bool = False
    payload: str | _ReasoningAccumulator | _ToolUseAccumulator | None = None
    kinds: set[str] = field(default_factory=set)

    def add_delta(self, delta: "ContentBlockDeltaTypeDef") -> ModelMessageChunk | ModelReasoning | None:
        # Remember every kind, even unsupported ones. Never replace a different
        # payload: mixed blocks are rejected at finish without delaying display.
        self.kinds.update(delta)
        if (text := delta.get("text")) is not None:
            if self.payload is None or isinstance(self.payload, str):
                self.payload = (self.payload or "") + text
            if text:
                return ModelMessageChunk(text)
        elif "reasoningContent" in delta:
            reasoning = delta["reasoningContent"]
            if not set(reasoning) <= {"text", "signature", "redactedContent"}:
                raise ValueError("Unsupported Bedrock reasoning delta")
            if self.payload is None:
                self.payload = _ReasoningAccumulator()
            if isinstance(self.payload, _ReasoningAccumulator):
                self.payload.add(reasoning)
            if reasoning_text := reasoning.get("text"):
                return ModelReasoning(reasoning_text)
        elif "toolUse" in delta:
            if not isinstance(self.payload, _ToolUseAccumulator):
                raise ValueError("Incomplete Bedrock ConverseStream response: missing toolUse start")
            if (arguments := delta["toolUse"].get("input")) is None:
                raise ValueError("Incomplete Bedrock ConverseStream response: missing toolUse input")
            self.payload.arguments += arguments
        return None


class _StreamAssembler:
    """Consume SDK frames in arrival order, then finish once after the iterator ends."""

    def __init__(self) -> None:
        self._blocks: dict[int, _BlockSlot] = {}
        self._message_start: Literal["missing", "valid", "invalid"] = "missing"
        self._finish_reason: str | None = None
        self._usage = Usage()

    def accept(self, event: "ConverseStreamOutputTypeDef") -> ModelMessageChunk | ModelReasoning | None:
        if "messageStart" in event:
            if self._message_start != "missing" or self._blocks or self._finish_reason is not None:
                self._message_start = "invalid"
            else:
                self._message_start = "valid" if event["messageStart"] else "invalid"
        elif block_start := event.get("contentBlockStart"):
            index = block_start["contentBlockIndex"]
            if self._finish_reason is not None or index in self._blocks:
                raise ValueError("Invalid Bedrock ConverseStream response: unexpected contentBlockStart")
            start = block_start.get("start", {})
            tool_start = start.get("toolUse")
            self._blocks[index] = _BlockSlot(
                payload=_ToolUseAccumulator(tool_start) if tool_start is not None else None, kinds=set(start)
            )
        elif block_delta := event.get("contentBlockDelta"):
            index = block_delta["contentBlockIndex"]
            slot = self._blocks.get(index)
            if self._finish_reason is not None or (slot is not None and slot.closed):
                raise ValueError("Invalid Bedrock ConverseStream response: unexpected contentBlockDelta")
            if slot is None:
                slot = self._blocks[index] = _BlockSlot()
            return slot.add_delta(block_delta.get("delta", {}))
        elif block_stop := event.get("contentBlockStop"):
            index = block_stop["contentBlockIndex"]
            slot = self._blocks.get(index)
            if self._finish_reason is not None or (slot is not None and slot.closed):
                raise ValueError("Invalid Bedrock ConverseStream response: unexpected contentBlockStop")
            if slot is None:
                slot = self._blocks[index] = _BlockSlot()
            slot.closed = True
        elif message_stop := event.get("messageStop"):
            if self._finish_reason is not None:
                raise ValueError("Invalid Bedrock ConverseStream response: duplicate messageStop")
            if any(not slot.closed for slot in self._blocks.values()):
                raise ValueError("Incomplete Bedrock ConverseStream response: missing contentBlockStop")
            self._finish_reason = message_stop["stopReason"]
        elif metadata := event.get("metadata"):
            self._usage = normalize_usage(metadata.get("usage"))
        return None

    def finish(self) -> _CompletedResponse:
        # Never hand a partially received round to the tool executor.
        if self._finish_reason is None:
            raise ValueError("Incomplete Bedrock ConverseStream response: missing messageStop")
        has_calls = any(isinstance(slot.payload, _ToolUseAccumulator) for slot in self._blocks.values())
        _require_tool_stop_reason(self._finish_reason, has_calls, "ConverseStream")
        if has_calls:
            # Older text streams need not have a well-formed start, but tool rounds do.
            if self._message_start == "missing":
                raise ValueError("Incomplete Bedrock ConverseStream response: missing messageStart before content")
            if self._message_start == "invalid":
                raise ValueError("Invalid Bedrock ConverseStream response: empty, duplicate or late messageStart")

        text_parts: list[str] = []
        replay_blocks: list[ContentBlockUnionTypeDef] = []
        calls: list[ToolCallEvent] = []
        content_kinds: set[str] = set()
        missing_blocks = has_reasoning_data = False
        for expected, (index, slot) in enumerate(sorted(self._blocks.items())):
            kinds = slot.kinds
            if len(kinds) > 1 and ("toolUse" in kinds or {"text", "reasoningContent"} <= kinds):
                raise ValueError("Invalid Bedrock ConverseStream response: mixed content block kinds")
            # A slot without a payload kind can hide a missing reasoning block.
            # The SDK reports unknown union members as SDK_UNKNOWN_MEMBER, not an empty slot.
            missing_blocks |= index != expected or not kinds
            content_kinds.update(kinds)
            payload = slot.payload
            if isinstance(payload, str):
                text_parts.append(payload)
                replay_blocks.append({"text": payload})
            elif isinstance(payload, _ReasoningAccumulator):
                if (reasoning := payload.to_block()) is not None:
                    has_reasoning_data = True
                    replay_blocks.append({"reasoningContent": reasoning})
            elif isinstance(payload, _ToolUseAccumulator):
                tool_use, call = payload.finish()
                calls.append(call)
                replay_blocks.append({"toolUse": tool_use})

        has_reasoning = "reasoningContent" in content_kinds
        if (has_reasoning or calls) and missing_blocks:
            raise ValueError("Incomplete Bedrock ConverseStream response: missing content block")
        can_replay = has_reasoning and _can_replay_reasoning_content(content_kinds, has_calls=bool(calls))
        if can_replay and len(replay_blocks) != len(self._blocks):
            raise ValueError("Incomplete Bedrock ConverseStream response: missing content block data")
        message: ModelMessage | MultipartModelMessage | None = None
        if has_reasoning_data and text_parts:
            message = MultipartModelMessage(text_parts)
        elif text := "".join(text_parts):
            message = ModelMessage(text)
        return _CompletedResponse(
            message, calls, self._usage, self._finish_reason, replay_blocks if can_replay else None
        )


def _require_tool_stop_reason(finish_reason: str | None, has_calls: bool, operation: str) -> None:
    # Bedrock requests client-side tool execution only with stopReason=tool_use.
    if (finish_reason == "tool_use") != has_calls:
        raise ValueError(f"Incomplete Bedrock {operation} response: inconsistent tool calls and stopReason")


def _tool_call(
    tool_use: "ToolUseBlockTypeDef | ToolUseBlockOutputTypeDef", operation: str, *, arguments_text: str | None = None
) -> ToolCallEvent:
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


def _require_signed_tool_reasoning(blocks: Sequence["ContentBlockUnionTypeDef"]) -> None:
    if not blocks or "reasoningContent" not in blocks[0]:
        raise ValueError("Invalid Bedrock reasoning tool round: expected a leading reasoning block")
    for block in blocks:
        if "reasoningContent" not in block:
            continue
        reasoning = block["reasoningContent"]
        if "reasoningText" in reasoning and not reasoning["reasoningText"].get("signature"):
            raise ValueError("Invalid Bedrock reasoning tool round: missing reasoning signature")


def _can_replay_reasoning_content(content_kinds: Iterable[str], *, has_calls: bool) -> bool:
    unsupported = _unsupported_reasoning_content(content_kinds)
    if unsupported and has_calls:
        # A tool round cannot continue with a partial native assistant message.
        raise ValueError(f"Unsupported Bedrock reasoning response content: {', '.join(sorted(unsupported))}")
    return not unsupported
