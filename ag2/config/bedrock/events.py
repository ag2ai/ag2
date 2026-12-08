# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Self

from ag2.events import BaseEvent, Field, ModelResponse, MultipartModelMessage, ProviderReplay, ToolCallEvent
from ag2.events._serialization import deserialize_value, serialize_value

if TYPE_CHECKING:
    from types_aiobotocore_bedrock_runtime.type_defs import (
        ContentBlockUnionTypeDef,
        MessageTypeDef,
        ReasoningContentBlockOutputTypeDef,
        ToolTypeDef,
        ToolUseBlockOutputTypeDef,
        ToolUseBlockTypeDef,
    )


def _unsupported_reasoning_content(kinds: Iterable[str]) -> set[str]:
    return set(kinds) - {"reasoningContent", "text", "toolUse"}


def _replay_fingerprint(value: object) -> str:
    # Persisted format: serialize_value preserves binary blocks before JSON canonicalization.
    return sha256(json.dumps(serialize_value(value), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _matches_tool_use(native: "ToolUseBlockTypeDef | ToolUseBlockOutputTypeDef", call: ToolCallEvent) -> bool:
    try:
        if native["toolUseId"] != call.id or native["name"] != call.name:
            return False
        # JSON distinguishes true from 1. Read the decoded view on a copy so
        # validation does not populate the history event's arguments cache.
        expected = json.dumps(native["input"], sort_keys=True, allow_nan=False)
        return (
            json.dumps(json.loads(call.arguments or "{}"), sort_keys=True, allow_nan=False) == expected
            and json.dumps(copy(call).serialized_arguments, sort_keys=True, allow_nan=False) == expected
        )
    except (KeyError, TypeError, ValueError):
        return False


def _decode_reasoning_block(block: dict[str, Any]) -> dict[str, Any]:
    return {
        key: deserialize_value(value, bytes) if key == "redactedContent" else deserialize_value(value)
        for key, value in block.items()
    }


def _decode_reasoning_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_decode_reasoning_block(block) for block in blocks]


def _decode_replay_blocks(blocks: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if blocks is None:
        return None
    # Only Bedrock's redacted payload is binary. Tool inputs can contain literal wire-marker keys.
    return [
        {
            key: _decode_reasoning_block(value) if key == "reasoningContent" else deserialize_value(value)
            for key, value in block.items()
        }
        for block in blocks
    ]


@dataclass(frozen=True, slots=True)
class _ConverseReplayScope:
    model: str
    system: str
    tools: Sequence["ToolTypeDef"]

    def fingerprint(self, messages: Sequence["MessageTypeDef"]) -> str:
        return _replay_fingerprint({
            "model": self.model,
            "system": self.system,
            "tools": self.tools,
            "messages": messages,
        })


class BedrockReasoningEvent(BaseEvent, ProviderReplay):
    """Standalone reasoning carrier retained for reading older Bedrock history."""

    __replay_role__ = "turn"

    blocks: list["ReasoningContentBlockOutputTypeDef"] = Field(kw_only=False, repr=False)

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], /, *, field_decoders: Mapping[str, Callable[[Any], Any]] | None = None
    ) -> Self:
        return super().from_dict(data, field_decoders={"blocks": _decode_reasoning_blocks, **(field_decoders or {})})


class _BedrockReplayGuard(BaseEvent):
    """Record that a tool round required replay before middleware saw the response."""

    __conversational__ = False

    call_ids: list[str] = Field(kw_only=False)


class BedrockReasoningResponse(ModelResponse):
    """Keep Converse replay blocks and their tool calls in a single history event.

    Fingerprints bind the ordered blocks to the original request without storing
    another copy of that request. ``ModelReasoning`` remains a separate display event.
    """

    replay_blocks: list["ContentBlockUnionTypeDef"] | None = Field(default=None, repr=False)
    request_fingerprint: str | None = Field(default=None, repr=False)
    replay_fingerprint: str | None = Field(default=None, repr=False)

    def _unchanged_blocks(self) -> list["ContentBlockUnionTypeDef"] | None:
        blocks = self.replay_blocks
        if (
            not blocks
            or not any("reasoningContent" in block for block in blocks)
            or any(len(block) != 1 for block in blocks)
            or _unsupported_reasoning_content(kind for block in blocks for kind in block)
        ):
            return None
        text_parts = [block["text"] for block in blocks if "text" in block]
        if isinstance(self.message, MultipartModelMessage):
            if text_parts != self.message.parts:
                return None
        elif "".join(text_parts) != (self.content or ""):
            return None
        calls = [block["toolUse"] for block in blocks if "toolUse" in block]
        if len(calls) != len(self.tool_calls) or not all(
            _matches_tool_use(native, call) for native, call in zip(calls, self.tool_calls.calls, strict=True)
        ):
            return None
        if self.replay_fingerprint is not None and self.replay_fingerprint != _replay_fingerprint(blocks):
            return None
        return blocks

    def to_dict(self) -> dict[str, Any]:
        if self.replay_blocks is not None and self._unchanged_blocks() is None:
            # Keep the edited response and its replay obligation, not the native
            # copy of data that middleware removed. Never rewrite signed blocks.
            snapshot = copy(self)
            snapshot.replay_blocks = None
            snapshot.replay_fingerprint = None
            snapshot.request_fingerprint = None
            return BaseEvent.to_dict(snapshot)
        return super().to_dict()

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], /, *, field_decoders: Mapping[str, Callable[[Any], Any]] | None = None
    ) -> Self:
        return super().from_dict(
            data, field_decoders={"replay_blocks": _decode_replay_blocks, **(field_decoders or {})}
        )
