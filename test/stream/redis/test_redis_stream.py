# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from base64 import b64encode
from collections.abc import Callable
from typing import Annotated, Any
from uuid import UUID, uuid4

import pytest
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError

from ag2 import Agent, Context, Inject, ToolResult, tool
from ag2.compact import CompactTrigger, CompactionSummary, SummarizeCompact, TailWindowCompact
from ag2.events import (
    BaseEvent,
    BinaryInput,
    DataInput,
    DrainedModelRequest,
    HumanInputRequest,
    HumanMessage,
    ImageInput,
    MessageEnqueued,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolResultEvent,
    ToolResultsEvent,
    UnknownEvent,
    Usage,
)
from ag2.knowledge import EventLogWriter, KnowledgePlugin, KnowledgeStore, MemoryKnowledgeStore
from ag2.stream import MemoryStream
from ag2.streams.redis import RedisStorage, RedisStream, Serializer
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools.executor import nested_dispatch
from ag2.tools.subagents import background_agent_tool, persistent_stream

from ._decoders import decode_text_turn as _decode_text_turn

pytestmark = [pytest.mark.redis, pytest.mark.asyncio]


def _expected_record(event: BaseEvent, serializer: Serializer) -> BaseEvent:
    if serializer is Serializer.PICKLE:
        return event
    event_type = type(event)
    return UnknownEvent(type_name=f"{event_type.__module__}.{event_type.__qualname__}", data=event.to_dict())


async def _start_and_find_channel(stream: RedisStream, broker: Redis) -> bytes | str:
    before = set(await broker.pubsub_channels())
    # send() waits for the broker to acknowledge the subscription.
    await stream.send(TextInput("ready"), context=Context(stream))
    [channel] = set(await broker.pubsub_channels()) - before
    return channel


class TestRedisStorage:
    async def test_save_and_get_history(
        self, redis_storage: RedisStorage, serializer: Serializer, stream_id: UUID
    ) -> None:
        stream = MemoryStream(redis_storage, id=stream_id)
        event = ToolCallEvent(name="func1", arguments="test")
        await redis_storage.save_event(event, Context(stream))
        assert list(await redis_storage.get_history(stream_id)) == [_expected_record(event, serializer)]

    async def test_set_history(self, redis_storage: RedisStorage, serializer: Serializer, stream_id: UUID) -> None:
        events = [ToolCallEvent(name="func1", arguments="a"), ToolCallEvent(name="func2", arguments="b")]
        await redis_storage.set_history(stream_id, events)
        assert list(await redis_storage.get_history(stream_id)) == [_expected_record(e, serializer) for e in events]

    async def test_set_history_replaces(
        self, redis_storage: RedisStorage, serializer: Serializer, stream_id: UUID
    ) -> None:
        await redis_storage.set_history(stream_id, [ToolCallEvent(name="old", arguments="x")])
        replacement = ToolCallEvent(name="new", arguments="y")
        await redis_storage.set_history(stream_id, [replacement])
        assert list(await redis_storage.get_history(stream_id)) == [_expected_record(replacement, serializer)]

    async def test_drop_history(self, redis_storage: RedisStorage, stream_id: UUID) -> None:
        await redis_storage.set_history(stream_id, [ToolCallEvent(name="f", arguments="a")])
        await redis_storage.drop_history(stream_id)
        assert list(await redis_storage.get_history(stream_id)) == []

    async def test_empty_history(self, redis_storage: RedisStorage, stream_id: UUID) -> None:
        assert list(await redis_storage.get_history(stream_id)) == []


class _CustomRedisEvent(ModelMessage):
    pass


async def test_agent_replays_text_turns_with_an_explicit_decoder(redis_socket: str) -> None:
    first_response = ModelResponse(ModelMessage("answer one"), usage=Usage(prompt_tokens=5, completion_tokens=2))
    second_response = ModelResponse(ModelMessage("answer two"), usage=Usage(prompt_tokens=8, completion_tokens=3))
    config = TrackingConfig(TestConfig(first_response, second_response, persistent=True))
    agent = Agent("test", config=config)
    url = f"unix://{redis_socket}"
    prefix = f"ag2:test:{uuid4()}"
    first = RedisStream(url, prefix=prefix, decode_history=_decode_text_turn)
    second = RedisStream(url, prefix=prefix, id=first.id, decode_history=_decode_text_turn)
    try:
        first_reply = await agent.ask("question one", stream=first)
        assert (await first_reply.usage()).total == Usage(prompt_tokens=5, completion_tokens=2)
        second_reply = await agent.ask("question two", stream=second)
        [call_one, call_two] = config.calls
        assert call_one.messages == (ModelRequest([TextInput("question one")]),)
        assert call_two.messages == (
            ModelRequest([TextInput("question one")]),
            first_response,
            ModelRequest([TextInput("question two")]),
        )
        report = await second_reply.usage()
        assert [record.usage for record in report.records] == [first_response.usage, second_response.usage]
        assert report.total == Usage(prompt_tokens=13, completion_tokens=5)
        raw_history = list(await first.history.storage.get_history(first.id))
        assert raw_history and all(isinstance(record, UnknownEvent) for record in raw_history)
    finally:
        await first.close()
        await second.close()


@pytest.mark.parametrize("serializer", [Serializer.JSON], indirect=True)
async def test_agent_requires_json_history_decoder_before_writing(redis_stream: Callable[..., RedisStream]) -> None:
    stream = redis_stream()
    config = TrackingConfig(TestConfig("unreachable"))
    agent = Agent("test", config=config)

    with pytest.raises(ValueError, match="explicit decode_history"):
        await agent.ask("question", stream=stream)

    assert list(await stream.history.get_events()) == []
    assert config.calls == []


@pytest.mark.parametrize("serializer", [Serializer.JSON], indirect=True)
@pytest.mark.parametrize("resume", [False, True], ids=["ask", "resume"])
async def test_storage_only_stream_requires_decoder_before_writing(redis_storage: RedisStorage, resume: bool) -> None:
    stream = MemoryStream(storage=redis_storage)
    config = TrackingConfig(TestConfig("unreachable"))
    agent = Agent("test", config=config)
    original = ModelRequest([TextInput("original question")])
    if resume:
        await stream.send(original, Context(stream))

    with pytest.raises(ValueError, match="explicit decode_history"):
        if resume:
            await agent.resume(ModelRequest([TextInput("new question")]), stream=stream)
        else:
            await agent.ask("new question", stream=stream)

    expected = [_expected_record(original, Serializer.JSON)] if resume else []
    assert list(await redis_storage.get_history(stream.id)) == expected
    assert config.calls == []


@pytest.mark.parametrize("serializer", [Serializer.JSON], indirect=True)
@pytest.mark.parametrize("persistent", [False, True])
async def test_delegated_agent_inherits_json_history_decoder(
    redis_stream: Callable[..., RedisStream], persistent: bool
) -> None:
    first_answer = ModelResponse(ModelMessage("worker finished"))
    worker_config = TrackingConfig(TestConfig(first_answer, "worker finished", persistent=True))
    task = Agent("worker", config=worker_config).as_tool(
        description="Run the task", stream=persistent_stream() if persistent else None
    )
    parent_config = TestConfig(
        ToolCallEvent(name=task.name, arguments='{"objective":"child question"}'),
        ToolCallEvent(name=task.name, arguments='{"objective":"follow-up"}'),
        "parent done",
    )
    agent = Agent("parent", config=parent_config, tools=[task])
    stream = redis_stream(decode_history=_decode_text_turn)
    results: asyncio.Queue[ToolResultEvent] = asyncio.Queue()
    stream.where(ToolResultEvent).subscribe(results.put_nowait, sync_to_thread=False)

    reply = await agent.ask("delegate the task", stream=stream)

    assert reply.body == "parent done"
    first_call, second_call = worker_config.calls
    first_question = ModelRequest([TextInput("child question")])
    follow_up = ModelRequest([TextInput("follow-up")])
    assert first_call.messages == (first_question,)
    assert second_call.messages == ((first_question, first_answer, follow_up) if persistent else (follow_up,))
    assert [results.get_nowait().result.parts for _ in range(2)] == [[TextInput("worker finished")]] * 2


def _decode_hitl(record: UnknownEvent) -> BaseEvent | None:
    for cls in (HumanInputRequest, HumanMessage, ToolCallEvent):
        if record.type_name == f"{cls.__module__}.{cls.__qualname__}":
            return cls.from_dict(record.data)
    return _decode_profile_turn(record)


async def test_nested_reply_after_reopening_redis_stream(redis_stream: Callable[..., RedisStream]) -> None:
    @tool
    async def lookup(context: Context) -> None:
        await context.input("private question")

    @tool
    async def report(context: Context) -> str:
        async with nested_dispatch(context, allowed=[lookup]) as dispatch:
            await dispatch("lookup", {})
        return "public result"

    def answer(request: HumanInputRequest) -> str:
        return "initial answer"

    prefix = f"ag2:test:{uuid4()}"
    first = redis_stream(prefix=prefix, decode_history=_decode_hitl)
    outer = ToolCallEvent("report")
    agent = Agent("test", config=TestConfig(outer, "done"), tools=[report, lookup])
    await agent.ask("run report", stream=first, hitl_hook=answer)
    await first.close()

    restored = redis_stream(prefix=prefix, id=first.id, decode_history=_decode_hitl)
    (question,) = await restored.history.where(HumanInputRequest).all()
    await Context(stream=restored).send(HumanMessage("late answer", parent_id=question.id))
    await Context(stream=restored).send(HumanMessage("public answer", parent_id="direct"))
    config = TrackingConfig(TestConfig("done"))
    await agent.ask("continue", stream=restored, config=config)
    (continued,) = config.calls
    assert [e.content for e in continued.messages if isinstance(e, HumanMessage)] == ["public answer"]
    assert [e for e in continued.messages if isinstance(e, ToolResultsEvent)] == [
        ToolResultsEvent([ToolResultEvent.from_call(outer, "public result")])
    ]
    initial, late, public = await restored.history.where(HumanMessage).all()
    assert initial.outer_call_id == outer.id
    assert late.parent_id == question.id
    assert public.outer_call_id is None


class _RetainLast:
    async def compact(self, events: list[BaseEvent], context: Context, store: KnowledgeStore | None) -> list[BaseEvent]:
        return events[-1:]


@pytest.mark.parametrize("serializer", [Serializer.JSON], indirect=True)
@pytest.mark.parametrize("compact", [None, TailWindowCompact(target=1), _RetainLast()], ids=["none", "tail", "custom"])
async def test_knowledge_archives_raw_records_omitted_from_replay(
    redis_stream: Callable[..., RedisStream], compact: TailWindowCompact | _RetainLast | None
) -> None:
    prefix = f"ag2:test:{uuid4()}"
    stream = redis_stream(prefix=prefix, decode_history=_decode_text_turn)
    raw_reader = redis_stream(prefix=prefix, id=stream.id)
    note = ModelMessage("archival note", metadata={"sections": ["test", {"page": 2}]})
    await stream.send(note, context=Context(stream))
    store = MemoryKnowledgeStore()
    plugin = KnowledgePlugin(
        store,
        expose_tool=False,
        compact=compact,
        compact_trigger=CompactTrigger(max_events=1) if compact is not None else None,
    )
    config = TrackingConfig(TestConfig("answer"))
    agent = Agent("test", config=config, plugins=[plugin])

    reply = await agent.ask("question", stream=stream)

    assert reply.body == "answer"
    [call] = config.calls
    assert call.messages == (ModelRequest([TextInput("question")]),)
    archive = await EventLogWriter(store).load(stream.id)
    expected_note = _expected_record(note, Serializer.JSON)
    assert isinstance(expected_note, UnknownEvent)
    live = list(await raw_reader.history.get_events())
    assert archive.count(expected_note) == 1
    if compact is None:
        assert archive == live
    else:
        assert expected_note not in live
        # An identical publication on a later pass is a second record, not
        # covered by the copy already in an older archive segment.
        await stream.send(note, context=Context(stream))
        await agent.ask("next question", stream=stream)
        assert (await EventLogWriter(store).load(stream.id)).count(expected_note) == 2


@pytest.mark.parametrize("serializer", [Serializer.JSON], indirect=True)
async def test_compaction_replays_summary_and_retains_usage(redis_stream: Callable[..., RedisStream]) -> None:
    stream = redis_stream(decode_history=_decode_text_turn)
    first_response = ModelResponse(ModelMessage("first answer"), usage=Usage(prompt_tokens=5, completion_tokens=2))
    second_response = ModelResponse(ModelMessage("second answer"), usage=Usage(prompt_tokens=8, completion_tokens=3))
    config = TrackingConfig(TestConfig(first_response, second_response, persistent=True))
    plugin = KnowledgePlugin(
        MemoryKnowledgeStore(),
        expose_tool=False,
        compact=SummarizeCompact(target=1, config=TestConfig("earlier context")),
        compact_trigger=CompactTrigger(max_events=1),
    )
    agent = Agent("test", config=config, plugins=[plugin])

    await agent.ask("first question", stream=stream)
    reply = await agent.ask("second question", stream=stream)

    summary, *turns = config.calls[1].messages
    assert isinstance(summary, CompactionSummary)
    assert summary.summary == "earlier context"
    assert turns == [first_response, ModelRequest([TextInput("second question")])]
    assert (await reply.usage()).total == Usage(prompt_tokens=13, completion_tokens=5)


class TestRedisStream:
    @pytest.mark.parametrize("serializer", [Serializer.JSON], indirect=True)
    async def test_json_preserves_custom_event_for_history_and_pubsub(
        self, redis_stream: Callable[..., RedisStream]
    ) -> None:
        prefix = f"ag2:test:{uuid4()}"
        sender = redis_stream(prefix=prefix)
        receiver = redis_stream(prefix=prefix, id=sender.id)
        ready = TextInput("ready")
        await receiver.send(ready, context=Context(receiver))
        received: asyncio.Queue[UnknownEvent] = asyncio.Queue()
        receiver.where(UnknownEvent).subscribe(received.put_nowait, sync_to_thread=False)

        event = _CustomRedisEvent("custom", metadata={"tags": ["example"]})
        await sender.send(event, context=Context(sender))
        expected = _expected_record(event, Serializer.JSON)
        assert await asyncio.wait_for(received.get(), 5) == expected
        assert list(await receiver.history.get_events()) == [_expected_record(ready, Serializer.JSON), expected]

    @pytest.mark.parametrize("serializer", [Serializer.JSON], indirect=True)
    @pytest.mark.parametrize(
        "invalid_record",
        [b"not JSON", b'{"content":"missing label"}', b'{"__event__":42}', b'{"__event__":""}'],
        ids=["malformed-json", "missing-label", "non-string-label", "empty-label"],
    )
    async def test_pubsub_skips_invalid_envelopes_but_keeps_nested_fields_raw(
        self, redis_stream: Callable[..., RedisStream], redis_socket: str, invalid_record: bytes
    ) -> None:
        prefix = f"ag2:test:{uuid4()}"
        receiver = redis_stream(prefix=prefix)
        sender = redis_stream(prefix=prefix, id=receiver.id)
        received: asyncio.Queue[UnknownEvent] = asyncio.Queue()
        receiver.where(UnknownEvent).subscribe(received.put_nowait, sync_to_thread=False)

        async with Redis(unix_socket_path=redis_socket) as broker:
            channel = await _start_and_find_channel(receiver, broker)
            assert await broker.publish(channel, invalid_record) == 1
        # The next publication is a barrier: Redis delivers both in publication order.
        event = UnknownEvent(
            type_name="ag2.events.types.ModelMessage",
            data={"content": "still listening", "metadata": {"id": {"__uuid__": []}, "items": [None, {}, []]}},
        )
        await sender.send(event, context=Context(sender))
        assert await asyncio.wait_for(received.get(), 5) == event

    async def test_history_persists_across_instances(
        self, redis_stream: Callable[..., RedisStream], serializer: Serializer
    ) -> None:
        prefix = f"ag2:test:{uuid4()}"
        sender = redis_stream(prefix=prefix)
        event = ToolCallEvent(name="func1", arguments="a")
        await sender.send(event, context=Context(sender))

        reader = redis_stream(prefix=prefix, id=sender.id)
        assert list(await reader.history.get_events()) == [_expected_record(event, serializer)]

    async def test_pubsub_is_bidirectional_and_persists_each_event_once(
        self, redis_stream: Callable[..., RedisStream], serializer: Serializer
    ) -> None:
        prefix = f"ag2:test:{uuid4()}"
        left = redis_stream(prefix=prefix)
        right = redis_stream(prefix=prefix, id=left.id)
        left_context, right_context = Context(left), Context(right)
        ready = TextInput("ready")
        await right.send(ready, context=right_context)

        left_events: asyncio.Queue[BaseEvent] = asyncio.Queue()
        right_events: asyncio.Queue[BaseEvent] = asyncio.Queue()
        left.subscribe(left_events.put_nowait, sync_to_thread=False)
        right.subscribe(right_events.put_nowait, sync_to_thread=False)

        first = TextInput("from left")
        await left.send(first, context=left_context)
        assert left_events.get_nowait() is first
        assert await asyncio.wait_for(right_events.get(), 5) == _expected_record(first, serializer)
        second = ModelMessage("from right")
        await right.send(second, context=right_context)
        assert right_events.get_nowait() is second
        assert await asyncio.wait_for(left_events.get(), 5) == _expected_record(second, serializer)
        expected_history = [_expected_record(event, serializer) for event in (ready, first, second)]
        assert list(await left.history.get_events()) == expected_history

    async def test_pubsub_filters_local_and_remote_events(
        self, redis_stream: Callable[..., RedisStream], serializer: Serializer
    ) -> None:
        prefix = f"ag2:test:{uuid4()}"
        receiver = redis_stream(prefix=prefix, decode_history=_decode_text_turn)
        sender = redis_stream(prefix=prefix, id=receiver.id)
        concrete: asyncio.Queue[ToolCallEvent] = asyncio.Queue()
        receiver.where(ToolCallEvent).subscribe(concrete.put_nowait, sync_to_thread=False)

        local = ToolCallEvent(name="local")
        await receiver.send(local, context=Context(receiver))
        assert concrete.get_nowait() is local
        received: asyncio.Queue[BaseEvent] = asyncio.Queue()
        receiver.where(UnknownEvent if serializer is Serializer.JSON else TextInput).subscribe(
            received.put_nowait, sync_to_thread=False
        )
        context = Context(sender)
        message = ModelMessage("not a tool call")
        remote = ToolCallEvent(name="remote", arguments="{}")
        barrier = TextInput("after the tool call")
        for event in (message, remote, barrier):
            await sender.send(event, context=context)

        if serializer is Serializer.JSON:
            assert await asyncio.wait_for(received.get(), 5) == _expected_record(message, serializer)
            assert await asyncio.wait_for(received.get(), 5) == _expected_record(remote, serializer)
        assert await asyncio.wait_for(received.get(), 5) == _expected_record(barrier, serializer)
        if serializer is Serializer.PICKLE:
            assert concrete.get_nowait() == remote
        assert concrete.empty()

    async def test_send_surfaces_listener_connection_failure(self, redis_socket: str, serializer: Serializer) -> None:
        stream = RedisStream(f"unix://{redis_socket}.missing", serializer=serializer)
        try:
            with pytest.raises(RedisConnectionError):
                await asyncio.wait_for(stream.send(TextInput("hello"), context=Context(stream)), timeout=2)
        finally:
            await stream.close()

    async def test_close_releases_pubsub_subscription(
        self, redis_stream: Callable[..., RedisStream], redis_socket: str
    ) -> None:
        stream = redis_stream()
        async with Redis(unix_socket_path=redis_socket) as broker:
            channel = await _start_and_find_channel(stream, broker)
            await stream.close()
            # Query until the broker observes the disconnect on the listener connection.
            async with asyncio.timeout(5):
                while channel in await broker.pubsub_channels():
                    pass


async def test_image_input_round_trip(redis_storage: RedisStorage, serializer: Serializer, stream_id: UUID) -> None:
    original = ImageInput(data=b"\x89PNG\r\n\x1a\n" + b"\x00" * 32, media_type="image/png")
    await redis_storage.set_history(stream_id, [original])
    [restored] = await redis_storage.get_history(stream_id)
    if serializer is Serializer.JSON:
        assert isinstance(restored, UnknownEvent)
        assert restored.type_name == "ag2.events.input_events.BinaryInput"
        assert restored.data["data"] == {"__bytes__": b64encode(original.data).decode("ascii")}
        assert restored.data["media_type"] == "image/png"
        restored = BinaryInput.from_dict(restored.data)
    assert isinstance(restored, BinaryInput)
    assert restored == original


@tool
def _lookup_profile() -> dict[str, Any]:
    """Return structured profile data from an external service."""
    return {"profile": {"__dataclass__": "example.Profile", "data": {"name": "Ada"}}}


def _decode_result_part(fields: dict[str, Any]) -> TextInput | DataInput:
    if fields["__event__"] == "ag2.events.input_events.TextInput":
        return TextInput.from_dict(fields)
    return DataInput.from_dict(fields)


def _decode_profile_result(raw: dict[str, Any]) -> ToolResult:
    fields = raw["data"]
    return ToolResult(
        parts=[_decode_result_part(part) for part in fields["parts"]],
        final=fields["final"],
        metadata=fields["metadata"],
    )


def _decode_profile_result_event(data: dict[str, Any]) -> ToolResultEvent:
    return ToolResultEvent.from_dict(data, field_decoders={"result": _decode_profile_result})


def _decode_profile_results(results: list[dict[str, Any]]) -> list[ToolResultEvent]:
    return [_decode_profile_result_event(result) for result in results]


def _decode_profile_turn(record: UnknownEvent) -> BaseEvent | None:
    if record.type_name == "ag2.events.tool_events.ToolResultEvent":
        return _decode_profile_result_event(record.data)
    if record.type_name == "ag2.events.tool_events.ToolResultsEvent":
        return ToolResultsEvent.from_dict(record.data, field_decoders={"results": _decode_profile_results})
    return _decode_text_turn(record)


@tool
async def _wait_for_background(delivery: Annotated[asyncio.Future[MessageEnqueued], Inject("delivery")]) -> str:
    """Wait for the background note before the next model call."""
    await asyncio.wait_for(delivery, timeout=3)
    return "ready"


@pytest.mark.parametrize("serializer", [Serializer.JSON], indirect=True)
async def test_background_result_reaches_next_model_call(redis_stream: Callable[..., RedisStream]) -> None:
    stream = redis_stream(decode_history=_decode_profile_turn)
    worker_config = TrackingConfig(TestConfig("background note"))
    task = background_agent_tool(Agent("worker", config=worker_config), description="Get the note")
    config = TrackingConfig(
        TestConfig(
            ToolCallEvent(name=task.name, arguments='{"objective":"Get the note"}'),
            ToolCallEvent(name=_wait_for_background.name, arguments="{}"),
            "done",
        )
    )
    agent = Agent("test", config=config, tools=[task, _wait_for_background])

    async with stream.get(MessageEnqueued) as delivery:
        reply = await agent.ask("start", stream=stream, dependencies={"delivery": delivery})

    assert reply.body == "done"
    [worker_call] = worker_config.calls
    assert worker_call.messages == (ModelRequest([TextInput("Get the note")]),)
    [drained] = [event for event in config.calls[-1].messages if isinstance(event, DrainedModelRequest)]
    [part] = drained.parts
    assert isinstance(part, TextInput)
    assert part.content.endswith("(Get the note) completed:\nbackground note")


async def test_tool_result_marker_keys_remain_data(
    redis_stream: Callable[..., RedisStream], serializer: Serializer
) -> None:
    call = ToolCallEvent(name=_lookup_profile.name, arguments="{}")
    config = TrackingConfig(TestConfig(call, "done"))
    agent = Agent("test", config=config, tools=[_lookup_profile])
    stream = redis_stream(decode_history=_decode_profile_turn if serializer is Serializer.JSON else None)
    reply = await agent.ask("Look up profile", stream=stream)

    assert reply.body == "done"
    [result] = await stream.history.where(ToolResultEvent).all()
    [part] = result.result.parts
    assert isinstance(part, DataInput)
    assert part.data == {"profile": {"__dataclass__": "example.Profile", "data": {"name": "Ada"}}}
    [initial, followup] = config.calls
    assert initial.messages == (ModelRequest([TextInput("Look up profile")]),)
    [results] = [event for event in followup.messages if isinstance(event, ToolResultsEvent)]
    assert results == ToolResultsEvent([result])
