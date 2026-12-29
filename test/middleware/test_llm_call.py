# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence

import pytest

from ag2 import Agent, Context
from ag2.events import BaseEvent, ModelRequest, ModelResponse, TextInput
from ag2.middleware import BaseMiddleware, LLMCall, Middleware
from ag2.testing import TestConfig, TrackingConfig


class DoubleInput(BaseMiddleware):
    def __init__(self, event: BaseEvent, context: Context, tag: str, log: list[str]) -> None:
        super().__init__(event, context)
        self.tag = tag
        self.log = log

    async def on_llm_call(self, call_next: LLMCall, events: Sequence[BaseEvent], context: Context) -> ModelResponse:
        self.log.append(f"enter {self.tag}")
        last = events[-1]
        assert isinstance(last, ModelRequest)
        [part] = last.parts
        assert isinstance(part, TextInput)
        request = ModelRequest([TextInput(part.content * 2)])
        response = await call_next([*events[:-1], request], context)
        self.log.append(f"exit {self.tag}")
        return response


@pytest.mark.asyncio
@pytest.mark.parametrize("tags", ["a", "abc"])
async def test_llm_hooks_rewrite_only_the_current_request_and_unwind_in_reverse(tags: str) -> None:
    log: list[str] = []
    config = TrackingConfig(TestConfig("first", "second"))
    agent = Agent("test", config=config)
    reply = await agent.ask("original")

    chain = [Middleware(DoubleInput, tag=tag, log=log) for tag in tags]
    await reply.ask("1", middleware=chain)

    _, follow_up = config.calls
    assert follow_up.input_texts == ("original", "1" * (2 ** len(tags)))
    assert log == [*(f"enter {tag}" for tag in tags), *(f"exit {tag}" for tag in reversed(tags))]
