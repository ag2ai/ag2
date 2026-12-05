# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise the full Anthropic → A2A transport with HTTP fixtures, not a TestConfig.

TestConfig cannot exercise the SDK's pause_turn continuation within one model call.
"""

from collections import deque

import httpx2
import pytest
from anthropic.types import Message, TextBlock, Usage

pytest.importorskip("a2a")

from ag2 import Agent
from ag2.a2a import A2AConfig, A2AServer, build_card
from ag2.a2a.testing import make_test_client_factory
from ag2.config import AnthropicConfig
from test.config.anthropic._helpers import stream_response


@pytest.mark.asyncio
async def test_paused_and_final_text_each_stream_once() -> None:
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
        content=[TextBlock(type="text", text="Final.")],
        stop_reason="end_turn",
        usage=Usage(input_tokens=1, output_tokens=1),
    )
    replies = deque([stream_response(paused), stream_response(finished)])
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _: replies.popleft())) as http:
        upstream = AnthropicConfig("claude-sonnet-5", streaming=True, api_key="test", http_client=http)
        server_agent = Agent("server", config=upstream)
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
    assert reply.body == "Paused. Final."
