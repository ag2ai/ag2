# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING

from ag2.events import BaseEvent, Field, ModelResponse, ProviderReplay
from ag2.events._serialization import serialize_value

if TYPE_CHECKING:
    from types_aiobotocore_bedrock_runtime.type_defs import (
        ContentBlockUnionTypeDef,
        MessageTypeDef,
        ReasoningContentBlockOutputTypeDef,
        ToolTypeDef,
    )


def _unsupported_reasoning_content(kinds: Iterable[str]) -> set[str]:
    return set(kinds) - {"reasoningContent", "text", "toolUse"}


@dataclass(frozen=True, slots=True)
class _ConverseReplayScope:
    model: str
    system: str
    tools: Sequence["ToolTypeDef"]

    def fingerprint(self, messages: Sequence["MessageTypeDef"]) -> str:
        # The replay can be bound to the model, system prompt, tools and prior messages.
        # serialize_value preserves binary blocks before canonicalizing JSON.
        request = {"model": self.model, "system": self.system, "tools": self.tools, "messages": messages}
        return sha256(json.dumps(serialize_value(request), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class BedrockReasoningEvent(BaseEvent, ProviderReplay):
    """Standalone reasoning carrier retained for reading older Bedrock history."""

    __replay_role__ = "turn"

    blocks: list["ReasoningContentBlockOutputTypeDef"] = Field(kw_only=False, repr=False)


class BedrockReasoningResponse(ModelResponse):
    """Keep Converse replay blocks and their tool calls in a single history event.

    Only the original request's fingerprint is persisted, not a second copy of
    its messages. ``ModelReasoning`` remains a separate display event.
    """

    replay_blocks: list["ContentBlockUnionTypeDef"] | None = Field(default=None, repr=False)
    request_fingerprint: str | None = Field(default=None, repr=False)
