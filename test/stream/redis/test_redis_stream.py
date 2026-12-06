# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import AsyncIterator, Callable
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from anthropic.types import ServerToolUseBlock
from google.genai.types import Part
from openai.types.responses import ResponseReasoningItem
from redis.asyncio import Redis

from ag2 import Agent, Context, tool
from ag2.config.anthropic.events import AnthropicServerToolCallEvent
from ag2.config.gemini.events import GeminiServerToolCallEvent
from ag2.config.openai.events import OpenAIReasoningEvent
from ag2.events import (
    BaseEvent,
    BinaryInput,
    DataInput,
    ImageInput,
    ModelMessage,
    TextInput,
    ToolCallEvent,
    ToolResultEvent,
)
from ag2.stream import MemoryStream
from ag2.streams.redis import RedisStorage, RedisStream, Serializer
from ag2.testing import TestConfig

pytestmark = [pytest.mark.redis, pytest.mark.asyncio]


@pytest_asyncio.fixture(params=[Serializer.JSON, Serializer.PICKLE], ids=["json", "pickle"])
async def redis_stream(redis_socket: str, request: pytest.FixtureRequest) -> AsyncIterator[Callable[..., RedisStream]]:
    streams: list[RedisStream] = []

    def make_stream(*, prefix: str | None = None, id: UUID | None = None) -> RedisStream:
        stream = RedisStream(
            f"unix://{redis_socket}",
            prefix=prefix or f"ag2:test:{uuid4()}",
            id=id,
            serializer=request.param,
        )
        streams.append(stream)
        return stream

    yield make_stream

    for stream in streams:
        await stream.close()


@pytest_asyncio.fixture(params=[Serializer.JSON, Serializer.PICKLE], ids=["json", "pickle"])
async def redis_storage(redis_socket: str, request: pytest.FixtureRequest) -> AsyncIterator[RedisStorage]:
    storage = RedisStorage(f"unix://{redis_socket}", prefix=f"ag2:test:{uuid4()}", serializer=request.param)
    yield storage
    await storage.close()


@pytest.fixture
def stream_id() -> UUID:
    return uuid4()


class TestRedisStorage:
    async def test_save_and_get_history(self, redis_storage: RedisStorage, stream_id: UUID) -> None:
        stream = MemoryStream(redis_storage, id=stream_id)
        event = ToolCallEvent(name="func1", arguments="test")
        await redis_storage.save_event(event, Context(stream))
        assert list(await redis_storage.get_history(stream_id)) == [event]

    async def test_set_history(self, redis_storage: RedisStorage, stream_id: UUID) -> None:
        events = [ToolCallEvent(name="func1", arguments="a"), ToolCallEvent(name="func2", arguments="b")]
        await redis_storage.set_history(stream_id, events)
        assert list(await redis_storage.get_history(stream_id)) == events

    async def test_set_history_replaces(self, redis_storage: RedisStorage, stream_id: UUID) -> None:
        await redis_storage.set_history(stream_id, [ToolCallEvent(name="old", arguments="x")])
        replacement = ToolCallEvent(name="new", arguments="y")
        await redis_storage.set_history(stream_id, [replacement])
        assert list(await redis_storage.get_history(stream_id)) == [replacement]

    async def test_drop_history(self, redis_storage: RedisStorage, stream_id: UUID) -> None:
        await redis_storage.set_history(stream_id, [ToolCallEvent(name="f", arguments="a")])
        await redis_storage.drop_history(stream_id)
        assert list(await redis_storage.get_history(stream_id)) == []

    async def test_empty_history(self, redis_storage: RedisStorage, stream_id: UUID) -> None:
        assert list(await redis_storage.get_history(stream_id)) == []


class _UnregisteredRedisEvent(ModelMessage):
    pass


class TestRedisStream:
    @pytest.mark.parametrize("redis_stream", [Serializer.JSON], indirect=True)
    async def test_json_reader_rejects_unmarked_subclass_for_history_and_pubsub(
        self, redis_stream: Callable[..., RedisStream]
    ) -> None:
        prefix = f"ag2:test:{uuid4()}"
        sender = redis_stream(prefix=prefix)
        receiver = redis_stream(prefix=prefix, id=sender.id)
        first = TextInput("ready")
        await receiver.send(first, context=Context(receiver))
        received: asyncio.Queue[BaseEvent] = asyncio.Queue()
        receiver.subscribe(lambda event: received.put_nowait(event))

        context = Context(sender)
        await sender.send(_UnregisteredRedisEvent("not allowed"), context=context)
        with pytest.raises(ValueError, match="_UnregisteredRedisEvent"):
            await receiver.history.get_events()

        next_event = GeminiServerToolCallEvent(id="ground-1", name="grounding", part=Part(text="still listening"))
        await sender.send(next_event, context=context)
        assert await asyncio.wait_for(received.get(), 5) == next_event

    @pytest.mark.parametrize("redis_stream", [Serializer.JSON], indirect=True)
    @pytest.mark.parametrize(
        "invalid_record",
        [
            b"not JSON",
            b'{"__event__":"ag2.events.types.ModelMessage","content":"bad","metadata":{"id":{"__uuid__":[]}}}',
        ],
        ids=["malformed-json", "invalid-marker"],
    )
    async def test_pubsub_continues_after_invalid_record(
        self, redis_stream: Callable[..., RedisStream], redis_socket: str, invalid_record: bytes
    ) -> None:
        prefix = f"ag2:test:{uuid4()}"
        receiver = redis_stream(prefix=prefix)
        sender = redis_stream(prefix=prefix, id=receiver.id)
        await receiver.send(TextInput("ready"), context=Context(receiver))
        received: asyncio.Queue[BaseEvent] = asyncio.Queue()
        receiver.subscribe(lambda event: received.put_nowait(event))

        async with Redis(unix_socket_path=redis_socket) as broker:
            [channel] = await broker.pubsub_channels(f"{prefix}:*")
            await broker.publish(channel, invalid_record)
        event = TextInput("still listening")
        await sender.send(event, context=Context(sender))
        assert await asyncio.wait_for(received.get(), 5) == event

    async def test_history_persists_across_instances(self, redis_stream: Callable[..., RedisStream]) -> None:
        prefix = f"ag2:test:{uuid4()}"
        sender = redis_stream(prefix=prefix)
        event = ToolCallEvent(name="func1", arguments="a")
        await sender.send(event, context=Context(sender))

        reader = redis_stream(prefix=prefix, id=sender.id)
        assert list(await reader.history.get_events()) == [event]

    async def test_pubsub_is_bidirectional_and_persists_each_event_once(
        self, redis_stream: Callable[..., RedisStream]
    ) -> None:
        prefix = f"ag2:test:{uuid4()}"
        left = redis_stream(prefix=prefix)
        right = redis_stream(prefix=prefix, id=left.id)
        left_context, right_context = Context(left), Context(right)
        ready = TextInput("ready")
        await right.send(ready, context=right_context)

        left_events: asyncio.Queue[BaseEvent] = asyncio.Queue()
        right_events: asyncio.Queue[BaseEvent] = asyncio.Queue()
        left.subscribe(lambda event: left_events.put_nowait(event))
        right.subscribe(lambda event: right_events.put_nowait(event))

        first = TextInput("from left")
        await left.send(first, context=left_context)
        assert await asyncio.wait_for(right_events.get(), 5) == first
        second = ModelMessage("from right")
        await right.send(second, context=right_context)
        assert await asyncio.wait_for(left_events.get(), 5) == first
        assert await asyncio.wait_for(left_events.get(), 5) == second
        assert await asyncio.wait_for(right_events.get(), 5) == second
        assert list(await left.history.get_events()) == [ready, first, second]

    async def test_remote_subscribers_can_filter_events(self, redis_stream: Callable[..., RedisStream]) -> None:
        prefix = f"ag2:test:{uuid4()}"
        receiver = redis_stream(prefix=prefix)
        sender = redis_stream(prefix=prefix, id=receiver.id)
        await receiver.send(TextInput("ready"), context=Context(receiver))
        received: asyncio.Queue[BaseEvent] = asyncio.Queue()
        receiver.where(ToolCallEvent).subscribe(lambda event: received.put_nowait(event))

        context = Context(sender)
        await sender.send(ModelMessage("ignored"), context=context)
        event = ToolCallEvent(name="func1", arguments="a")
        await sender.send(event, context=context)
        assert await asyncio.wait_for(received.get(), 5) == event

    async def test_close_releases_pubsub_subscription(
        self, redis_stream: Callable[..., RedisStream], redis_socket: str
    ) -> None:
        prefix = f"ag2:test:{uuid4()}"
        stream = redis_stream(prefix=prefix)
        await stream.send(TextInput("ready"), context=Context(stream))

        async with Redis(unix_socket_path=redis_socket) as broker:
            assert len(await broker.pubsub_channels(f"{prefix}:*")) == 1
            await stream.close()
            # Redis processes the disconnect on a different connection from this query.
            async with asyncio.timeout(5):
                while await broker.pubsub_channels(f"{prefix}:*"):  # noqa: ASYNC110
                    await asyncio.sleep(0.01)


class TestBinaryRoundTrip:
    async def test_image_input_round_trip(self, redis_storage: RedisStorage, stream_id: UUID) -> None:
        original = ImageInput(data=b"\x89PNG\r\n\x1a\n" + b"\x00" * 32, media_type="image/png")
        await redis_storage.set_history(stream_id, [original])
        [restored] = await redis_storage.get_history(stream_id)
        assert isinstance(restored, BinaryInput)
        assert restored == original

    async def test_gemini_server_tool_call_event(self, redis_storage: RedisStorage, stream_id: UUID) -> None:
        event = GeminiServerToolCallEvent(
            id="grounding-1",
            name="grounding",
            arguments='{"queries": ["ag2"]}',
            part=Part(text="search results for ag2"),
        )
        await redis_storage.set_history(stream_id, [event])
        [restored] = await redis_storage.get_history(stream_id)
        assert isinstance(restored, GeminiServerToolCallEvent)
        assert restored.part == event.part

    async def test_anthropic_server_tool_call_event(self, redis_storage: RedisStorage, stream_id: UUID) -> None:
        block = ServerToolUseBlock(id="srvtoolu_1", name="web_search", input={"query": "ag2"}, type="server_tool_use")
        event = AnthropicServerToolCallEvent.from_block(block)
        assert event is not None
        await redis_storage.set_history(stream_id, [event])
        [restored] = await redis_storage.get_history(stream_id)
        assert isinstance(restored, AnthropicServerToolCallEvent)
        assert restored.block == block

    async def test_openai_reasoning_event(self, redis_storage: RedisStorage, stream_id: UUID) -> None:
        item = ResponseReasoningItem(id="rs_1", type="reasoning", summary=[])
        event = OpenAIReasoningEvent("thinking...", item=item)
        await redis_storage.set_history(stream_id, [event])
        [restored] = await redis_storage.get_history(stream_id)
        assert isinstance(restored, OpenAIReasoningEvent)
        assert restored.item == item


@tool
def _lookup_profile() -> dict:
    """Return structured profile data from an external service."""
    return {"profile": {"__dataclass__": "example.Profile", "data": {"name": "Ada"}}}


async def test_tool_result_with_marker_keys_is_not_reconstructed(redis_stream: Callable[..., RedisStream]) -> None:
    agent = Agent(
        "test",
        config=TestConfig(ToolCallEvent(name=_lookup_profile.name, arguments="{}"), "done"),
        tools=[_lookup_profile],
    )
    stream = redis_stream()
    reply = await agent.ask("Look up profile", stream=stream)

    assert reply.body == "done"
    [result] = [event for event in await stream.history.get_events() if isinstance(event, ToolResultEvent)]
    [part] = result.result.parts
    assert isinstance(part, DataInput)
    assert part.data == {"profile": {"__dataclass__": "example.Profile", "data": {"name": "Ada"}}}
