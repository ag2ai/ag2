# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise the full Anthropic → A2A transport with HTTP fixtures, not a TestConfig.

TestConfig cannot exercise the SDK's pause_turn continuation within one model call.
"""

from collections import deque
from collections.abc import Sequence

import httpx2
import pytest
from anthropic.types import Message, TextBlock, Usage

pytest.importorskip("a2a")

from ag2 import Agent, Context
from ag2.a2a import A2AConfig, A2AServer, build_card
from ag2.a2a.testing import make_test_client_factory
from ag2.config import AnthropicConfig
from ag2.events import BaseEvent, ModelMessage, ModelResponse
from ag2.middleware import BaseMiddleware, Middleware
from ag2.middleware.base import LLMCall
from test.config.anthropic._helpers import stream_response


class _EditFinal(BaseMiddleware):
    def __init__(self, event: BaseEvent, context: Context, text: str) -> None:
        super().__init__(event, context)
        self.text = text

    async def on_llm_call(self, call_next: LLMCall, events: Sequence[BaseEvent], context: Context) -> ModelResponse:
        response = await call_next(events, context)
        response.message = ModelMessage(self.text) if self.text else None
        return response


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("streamed", "edited", "expected"),
    [
        ("Final.", None, "Paused. Final."),
        ("Final.", "Final. More.", "Paused. Final. More."),
        ("Final.", "Rewritten.", "Paused. Rewritten."),
        ("Final.", "", "Paused. "),
        (None, None, "Paused. "),
        (None, "Paused. ", "Paused. Paused. "),
    ],
    ids=["unchanged", "extended", "rewritten", "removed", "textless", "textless-with-middleware"],
)
async def test_paused_and_final_text_each_stream_once(streamed: str | None, edited: str | None, expected: str) -> None:
    paused = Message(
        id="msg_paused",
        type="message",
        role="assistant",
        model="claude-sonnet-5",
        content=[TextBlock(type="text", text="Paused. ")],
        stop_reason="pause_turn",
        usage=Usage(input_tokens=1, output_tokens=1),
    )
    finished = Message(
        id="msg_final",
        type="message",
        role="assistant",
        model="claude-sonnet-5",
        content=[TextBlock(type="text", text=streamed)] if streamed is not None else [],
        stop_reason="end_turn",
        usage=Usage(input_tokens=1, output_tokens=1),
    )
    replies = deque([stream_response(paused), stream_response(finished)])
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _: replies.popleft())) as http:
        upstream = AnthropicConfig("claude-sonnet-5", streaming=True, api_key="test", http_client=http)
        middleware = [Middleware(_EditFinal, text=edited)] if edited is not None else []
        server_agent = Agent("server", config=upstream, middleware=middleware)
        server = A2AServer(server_agent)
        url = "http://test"
        client = Agent(
            "client",
            config=A2AConfig.from_card(
                build_card(server_agent, url=url),
                httpx_client_factory=make_test_client_factory(server, url=url),
                streaming=True,
            ),
        )
        reply = await client.ask("Question")

    assert not replies
    assert reply.body == expected
