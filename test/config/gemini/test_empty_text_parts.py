# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Empty text at function-call boundaries must not produce invalid AG-UI deltas."""

import pytest
from google.genai import types

from ag2 import Context
from ag2.events import BaseEvent, ModelMessage, ModelMessageChunk, ModelReasoning, ModelResponse

from ._helpers import GeminiAPI, generate


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
class TestTextParts:
    async def test_empty_text_and_thought_are_not_emitted(
        self, api: GeminiAPI, context: Context, events: list[BaseEvent], streaming: bool
    ) -> None:
        api.reply_parts(types.Part(text=""), types.Part(text="", thought=True), streaming=streaming)

        response = await generate(api.config.copy(streaming=streaming), context)

        assert response == ModelResponse()
        assert events == []

    async def test_thoughts_and_empty_parts_do_not_interrupt_json(
        self, api: GeminiAPI, context: Context, events: list[BaseEvent], streaming: bool
    ) -> None:
        # The second part starts with a quoted '['; parsing it alone would fail validation.
        first = '{"mode": "A.5", "reasoning": "cut off at (\''
        last = "[util/env'), premature termination.\"}"
        api.reply_parts(
            types.Part(text=first),
            types.Part(text=""),
            types.Part(text="", thought=True),
            types.Part(text="thinking...", thought=True),
            types.Part(text=last),
            streaming=streaming,
        )

        response = await generate(api.config.copy(streaming=streaming), context)

        message = ModelMessage(first + last)
        assert response == ModelResponse(message)
        reasoning = ModelReasoning("thinking...")
        assert events == (
            [ModelMessageChunk(first), reasoning, ModelMessageChunk(last), message]
            if streaming
            else [reasoning, message]
        )
