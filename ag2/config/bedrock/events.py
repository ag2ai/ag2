# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING

from ag2.events import BaseEvent, Field, ProviderReplay

if TYPE_CHECKING:
    from types_aiobotocore_bedrock_runtime.type_defs import ReasoningContentBlockOutputTypeDef


class BedrockReasoningEvent(BaseEvent, ProviderReplay):
    """Reasoning content the Converse API requires echoed back unchanged.

    Converse rejects a follow-up request whose assistant turn carries ``toolUse``
    blocks without the ``reasoningContent`` block that preceded them
    (``ValidationException: Expected thinking or redacted_thinking, but found
    tool_use``), so the block is persisted as part of the assistant turn.
    ``ModelReasoning`` is still sent for display.
    """

    __replay_role__ = "turn"

    # Keep a response's blocks together so history trimming cannot split them.
    blocks: list["ReasoningContentBlockOutputTypeDef"] = Field(kw_only=False, repr=False)
