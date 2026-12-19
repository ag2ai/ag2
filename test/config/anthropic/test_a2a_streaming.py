# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise how A2A reconciles streamed text with the final model response."""

import asyncio
from collections.abc import Sequence

import pytest

pytest.importorskip("a2a")

from a2a.server.agent_execution import RequestContext
from a2a.server.context import ServerCallContext
from a2a.server.events import EventQueueLegacy
from a2a.types import SendMessageRequest, TaskArtifactUpdateEvent, TaskState, TaskStatusUpdateEvent
from fast_depends.pydantic import PydanticSerializer

from ag2 import Agent, Context, MemoryStream
from ag2.a2a import A2AConfig, A2AServer, build_card
from ag2.a2a.executor import AgentExecutor
from ag2.a2a.mappers.messages import build_user_message
from ag2.a2a.testing import make_test_client_factory
from ag2.events import (
    BaseEvent,
    ModelMessage,
    ModelMessageChunk,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
)
from ag2.middleware import BaseMiddleware, Middleware
from ag2.middleware.base import LLMCall
from ag2.testing import TestConfig
from ag2.tools import tool

_SERIALIZER = PydanticSerializer(pydantic_config={"arbitrary_types_allowed": True}, use_fastdepends_errors=False)


class _EditFinal(BaseMiddleware):
    def __init__(self, event: BaseEvent, context: Context, text: str) -> None:
        super().__init__(event, context)
        self.text = text

    async def on_llm_call(self, call_next: LLMCall, events: Sequence[BaseEvent], context: Context) -> ModelResponse:
        response = await call_next(events, context)
        response.message = ModelMessage(self.text)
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
    script: list[BaseEvent] = [ModelMessageChunk("Paused. "), ModelMessage("Paused. ")]
    if streamed is not None:
        script.append(ModelMessageChunk(streamed))
    script.append(ModelMessage(streamed or ""))
    upstream = TestConfig(*script, ModelResponse(ModelMessage(streamed) if streamed is not None else None))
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

    assert reply.body == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("message_completed", [False, True], ids=["chunk-only", "completed-message"])
async def test_a2a_keeps_chunks_when_provider_returns_no_final_message(message_completed: bool) -> None:
    script: list[BaseEvent] = [ModelMessageChunk("Streamed answer")]
    if message_completed:
        script.append(ModelMessage("Streamed answer"))
    server_agent = Agent("server", config=TestConfig(*script, ModelResponse()))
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
    upstream = TestConfig(
        ModelMessageChunk("Paused. "),
        ModelMessage("Paused. "),
        ModelMessageChunk("Original."),
        ModelMessage("Original."),
        ModelResponse(
            ModelMessage("Original."),
            tool_calls=ToolCallsEvent([ToolCallEvent(id="toolu_1", name="lookup", arguments="{}")]),
        ),
    )
    lookup = tool(name="lookup")(_lookup)
    schemas = await lookup.schemas(Context(stream=MemoryStream()))
    message = build_user_message([TextInput("Question")], serializer=_SERIALIZER, tool_schemas=schemas)
    request = RequestContext(ServerCallContext(), request=SendMessageRequest(message=message))
    queue = EventQueueLegacy()
    agent = Agent("server", config=upstream, middleware=[Middleware(_EditFinal, text=edited)])
    await AgentExecutor(agent).execute(request, queue)

    text = ""
    closes = 0
    edits = 0
    states: list[TaskState] = []
    while TaskState.TASK_STATE_INPUT_REQUIRED not in states:
        event = await asyncio.wait_for(queue.dequeue_event(), timeout=1)
        queue.task_done()
        if isinstance(event, TaskStatusUpdateEvent):
            states.append(event.status.state)
        if isinstance(event, TaskArtifactUpdateEvent):
            parts = [part.text for part in event.artifact.parts if part.HasField("text")]
            if parts:
                edits += not event.append and bool(text)
                text = (text if event.append else "") + "".join(parts)
                closes += event.last_chunk

    assert text == "Paused. " + edited
    assert edits == closes == 1
    assert states == [TaskState.TASK_STATE_WORKING, TaskState.TASK_STATE_INPUT_REQUIRED]
