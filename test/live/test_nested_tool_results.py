# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from functools import partial

import pytest

pytest.importorskip("openai")
pytest.importorskip("websockets")

from openai import AsyncOpenAI
from websockets.asyncio.server import ServerConnection, serve

from ag2 import Agent, Context, MemoryStream, tool
from ag2.events import HumanInputRequest, ToolCallEvent, ToolErrorEvent, ToolResultEvent
from ag2.live import LiveAgent, OpenAIRealTimeConfig
from ag2.testing import TestConfig
from ag2.tools.executor import nested_dispatch

from ._nested import finish, report


async def _record_replies(
    connection: ServerConnection, *, replies: list[dict[str, object]], call: str | None = None
) -> None:
    await connection.recv()  # session.update
    if call:
        await connection.send(
            json.dumps({
                "type": "response.output_item.done",
                "event_id": "event",
                "response_id": "response",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "item",
                    "call_id": "outer",
                    "name": call,
                    "arguments": "{}",
                    "status": "completed",
                },
            })
        )
    async for message in connection:
        replies.append(json.loads(message))


@pytest.mark.asyncio
async def test_openai_only_sends_outer_result() -> None:
    replies: list[dict[str, object]] = []
    handler = partial(_record_replies, replies=replies)
    async with asyncio.timeout(5), serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        async with AsyncOpenAI(api_key="test-key", websocket_base_url=f"ws://127.0.0.1:{port}") as client:
            agent = LiveAgent("assistant", config=OpenAIRealTimeConfig("gpt-realtime", client=client))
            async with agent.run() as context:
                outer = ToolCallEvent("report")
                success = ToolCallEvent("lookup", outer_call_id=outer.id)
                failure = ToolCallEvent("lookup", outer_call_id=outer.id)
                await context.send(ToolResultEvent.from_call(success, "private"))
                await context.send(ToolErrorEvent.from_call(failure, ValueError("private")))
                await context.send(ToolResultEvent.from_call(outer, "public"))

    assert replies == [
        {
            "type": "conversation.item.create",
            "item": {"type": "function_call_output", "call_id": outer.id, "output": "public"},
        },
        {"type": "response.create"},
    ]


@pytest.mark.asyncio
async def test_open_live_session_does_not_block_text_turn_on_same_stream() -> None:
    async with asyncio.timeout(5), serve(partial(_record_replies, replies=[]), "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        async with AsyncOpenAI(api_key="test-key", websocket_base_url=f"ws://127.0.0.1:{port}") as client:
            config = OpenAIRealTimeConfig("gpt-realtime", client=client)
            async with LiveAgent("voice", config=config, tools=[finish]).run() as context:
                reply = await Agent("text", config=TestConfig("done")).ask("hi", stream=context.stream)
                assert reply.body == "done"


@pytest.mark.asyncio
async def test_competing_live_session_cannot_receive_another_sessions_nested_call() -> None:
    stream = MemoryStream()
    ran: list[str] = []
    entering = asyncio.Event()

    @tool(name="finish")
    def other() -> None:
        ran.append("unauthorized")

    async def compete(agent: LiveAgent) -> None:
        entering.set()
        async with agent.run():
            await release.wait()

    release = asyncio.Event()
    async with asyncio.timeout(5), serve(partial(_record_replies, replies=[]), "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        async with AsyncOpenAI(api_key="test-key", websocket_base_url=f"ws://127.0.0.1:{port}") as client:
            config = OpenAIRealTimeConfig("gpt-realtime", client=client)
            primary = LiveAgent("primary", config=config, tools=[report, finish], stream=stream)
            secondary = LiveAgent("secondary", config=config, tools=[other], stream=stream)
            async with asyncio.TaskGroup() as group, primary.run() as context:
                group.create_task(compete(secondary))
                await entering.wait()
                await context.send(ToolCallEvent("report"))
                release.set()
    assert not ran
    assert [r.name for r in await stream.history.where(ToolResultEvent).all()] == ["finish", "report"]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["local", "nested_delegate", "direct_delegate"])
async def test_only_owning_live_session_answers_nested_question(route: str) -> None:
    stream = MemoryStream()
    answers: list[str] = []

    def unrelated(request: HumanInputRequest) -> str:
        return "unrelated"

    def owner(request: HumanInputRequest) -> str:
        return "owner"

    @tool
    async def lookup(context: Context) -> None:
        answers.append(await context.input("private question"))

    worker = Agent("worker", config=TestConfig(ToolCallEvent("lookup"), "done"), tools=[lookup])
    target = worker.as_tool(description="Ask worker") if route == "nested_delegate" else lookup

    @tool
    async def ask(context: Context) -> None:
        async with nested_dispatch(context, allowed=[target]) as dispatch:
            await dispatch(target.name, {"objective": "ask"} if route == "nested_delegate" else {})

    tools = [ask, target]
    call = ToolCallEvent("ask")
    if route == "direct_delegate":
        worker = Agent("worker", config=TestConfig(call, "done"), tools=tools)
        delegate = worker.as_tool(description="Ask worker")
        tools = [delegate]
        call = ToolCallEvent(delegate.name, arguments='{"objective":"ask"}')

    async with asyncio.timeout(5), serve(partial(_record_replies, replies=[]), "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        async with AsyncOpenAI(api_key="test-key", websocket_base_url=f"ws://127.0.0.1:{port}") as client:
            config = OpenAIRealTimeConfig("gpt-realtime", client=client)
            listener = LiveAgent("listener", config=config, stream=stream, hitl_hook=unrelated)
            agent = LiveAgent("owner", config=config, tools=tools, stream=stream, hitl_hook=owner)
            async with listener.run(), agent.run() as context:
                await context.send(call)
    assert answers == ["owner"]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["finish", "report"])
async def test_openai_returns_only_the_provider_requested_final(name: str) -> None:
    stream = MemoryStream()
    replies: list[dict[str, object]] = []
    async with (
        asyncio.timeout(5),
        serve(partial(_record_replies, replies=replies, call=name), "127.0.0.1", 0) as server,
    ):
        port = server.sockets[0].getsockname()[1]
        async with AsyncOpenAI(api_key="test-key", websocket_base_url=f"ws://127.0.0.1:{port}") as client:
            config = OpenAIRealTimeConfig("gpt-realtime", client=client)
            agent = LiveAgent("assistant", config=config, tools=[report, finish], stream=stream)
            async with stream.get(ToolResultEvent.parent_id == "outer") as settled, agent.run():
                await settled
    assert replies == [
        {
            "type": "conversation.item.create",
            "item": {"type": "function_call_output", "call_id": "outer", "output": "finished"},
        },
        {"type": "response.create"},
    ]
