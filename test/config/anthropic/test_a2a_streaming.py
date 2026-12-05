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
from anthropic.types import Message, TextBlock, ToolUseBlock, Usage

pytest.importorskip("a2a")

from a2a.server.agent_execution import RequestContext
from a2a.server.context import ServerCallContext
from a2a.server.events import EventQueueLegacy
from a2a.types import SendMessageRequest, TaskArtifactUpdateEvent, TaskState, TaskStatusUpdateEvent

from ag2 import Agent, Context, MemoryStream
from ag2.a2a import A2AConfig, A2AServer, build_card
from ag2.a2a.executor import AgentExecutor
from ag2.a2a.mappers.messages import build_user_message
from ag2.a2a.testing import make_test_client_factory
from ag2.config import AnthropicConfig
from ag2.events import BaseEvent, ModelMessage, ModelMessageChunk, ModelResponse, TextInput
from ag2.middleware import BaseMiddleware, Middleware
from ag2.middleware.base import LLMCall
from ag2.testing import TestConfig
from ag2.tools import tool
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
@pytest.mark.parametrize("text_in_start", [False, True], ids=["text-delta", "text-in-start"])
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
async def test_paused_and_final_text_each_stream_once(
    streamed: str | None, edited: str | None, expected: str, text_in_start: bool
) -> None:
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
    replies = deque([stream_response(paused, text_in_start=text_in_start), stream_response(finished)])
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


@pytest.mark.asyncio
async def test_a2a_keeps_chunks_when_provider_returns_no_final_message() -> None:
    server_agent = Agent("server", config=TestConfig(ModelMessageChunk("Streamed answer"), ModelResponse()))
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

    assert reply.body == "Streamed answer"


def _lookup() -> str:
    return "Found."


@pytest.mark.asyncio
@pytest.mark.parametrize("edited", ["Edited.", ""], ids=["rewrite", "remove"])
async def test_middleware_edit_is_applied_before_client_tool_handoff(edited: str) -> None:
    paused = Message(
        id="msg_paused",
        type="message",
        role="assistant",
        model="claude-sonnet-5",
        content=[TextBlock(type="text", text="Paused. ")],
        stop_reason="pause_turn",
        usage=Usage(input_tokens=1, output_tokens=1),
    )
    pending = Message(
        id="msg_pending",
        type="message",
        role="assistant",
        model=paused.model,
        content=[
            TextBlock(type="text", text="Original."),
            ToolUseBlock(type="tool_use", id="toolu_1", name="lookup", input={}),
        ],
        stop_reason="tool_use",
        usage=paused.usage,
    )
    lookup = tool(name="lookup")(_lookup)
    schemas = await lookup.schemas(Context(stream=MemoryStream()))
    message = build_user_message([TextInput("Question")], tool_schemas=schemas)
    request = RequestContext(ServerCallContext(), request=SendMessageRequest(message=message))
    queue = EventQueueLegacy()
    replies = deque([stream_response(paused), stream_response(pending)])
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _: replies.popleft())) as http:
        upstream = AnthropicConfig(paused.model, streaming=True, api_key="test", http_client=http)
        agent = Agent("server", config=upstream, middleware=[Middleware(_EditFinal, text=edited)])
        await AgentExecutor(agent).execute(request, queue)

    text = ""
    closes = 0
    edits = 0
    states: list[TaskState] = []
    while not queue.queue.empty():
        event = await queue.dequeue_event()
        queue.task_done()
        if isinstance(event, TaskStatusUpdateEvent):
            states.append(event.status.state)
        if isinstance(event, TaskArtifactUpdateEvent):
            parts = [part.text for part in event.artifact.parts if part.HasField("text")]
            if parts:
                edits += not event.append and bool(text)
                text = (text if event.append else "") + "".join(parts)
                closes += event.last_chunk

    assert not replies
    assert text == "Paused. " + edited
    assert edits == closes == 1
    assert states == [TaskState.TASK_STATE_WORKING, TaskState.TASK_STATE_INPUT_REQUIRED]
