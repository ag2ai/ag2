# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from ag2.events import BaseEvent, Field, ProviderReplay


class BedrockReasoningEvent(BaseEvent, ProviderReplay):
    """Reasoning content the Converse API requires echoed back unchanged.

    Converse rejects a follow-up request whose assistant turn carries ``toolUse``
    blocks without the ``reasoningContent`` block that preceded them
    (``ValidationException: Expected thinking or redacted_thinking, but found
    tool_use``), so the block is a replay anchor rather than a transient
    reasoning event. ``ModelReasoning`` is still sent for display.
    """

    __replay_role__ = "anchor"

    text: str = Field(default="", kw_only=False)
    signature: str | None = Field(default=None, repr=False)
    redacted_content: bytes | None = Field(default=None, repr=False)

    def to_block(self) -> dict[str, Any]:
        """Return the Converse ``reasoningContent`` block, unmodified."""
        if self.redacted_content is not None:
            return {"reasoningContent": {"redactedContent": self.redacted_content}}
        reasoning_text: dict[str, Any] = {"text": self.text}
        if self.signature is not None:
            reasoning_text["signature"] = self.signature
        return {"reasoningContent": {"reasoningText": reasoning_text}}
