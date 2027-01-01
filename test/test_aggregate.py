# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for AggregateStrategy, AggregateTrigger, and built-in strategies."""

import pickle
from functools import partial
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from dirty_equals import HasAttributes, IsPartialDict

from ag2 import Agent
from ag2 import Context as Context
from ag2.aggregate import (
    AggregateTrigger,
    ConversationSummaryAggregate,
    WorkingMemoryAggregate,
)
from ag2.config import ModelConfig
from ag2.events import (
    AggregationCompleted,
    AggregationFailed,
    AggregationStarted,
    BaseEvent,
    ClientToolHandoff,
    DrainedModelRequest,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolResult,
    ToolResultEvent,
    ToolResultsEvent,
    Usage,
)
from ag2.knowledge import EventLogWriter, KnowledgePlugin, MemoryKnowledgeStore
from ag2.stream import MemoryStream
from ag2.testing import TestConfig, TrackingConfig
from ag2.tools import tool
from ag2.tools.types import ClientTool
from ag2.types import RequestOrigin


def _local_tool() -> str:
    return "amber"


async def _queue_follow_up(origin: RequestOrigin, event: ModelResponse, context: Context) -> None:
    if event.content == "Answer before inbox.":
        context.stream.enqueue("follow-up", origin=origin)


def _agent_with_mixed_tools(config: ModelConfig, trigger: AggregateTrigger) -> tuple[Agent, TrackingConfig]:
    summary = TrackingConfig(TestConfig("Summary"))
    client_tool = ClientTool({"function": {"name": "remote", "description": "Remote tool", "parameters": {}}})
    agent = Agent(
        "counter",
        config=config,
        tools=[tool(_local_tool, name="local"), client_tool],
        plugins=[
            KnowledgePlugin(
                store=MemoryKnowledgeStore(),
                aggregate=ConversationSummaryAggregate(summary),
                aggregate_trigger=trigger,
            )
        ],
    )
    return agent, summary


async def _history_through_first_tool_results(stream: MemoryStream) -> list[BaseEvent]:
    events = list(await stream.history.get_events())
    for index, event in enumerate(events):
        if isinstance(event, ToolResultsEvent):
            return events[: index + 1]
    raise AssertionError("Expected a tool results batch to retry from")


def _decode_text_parts(parts: list[dict[str, Any]]) -> list[TextInput]:
    return [TextInput.from_dict(part) for part in parts]


def _decode_text_tool_result(payload: dict[str, Any]) -> ToolResult:
    fields = payload["data"]
    return ToolResult(parts=_decode_text_parts(fields["parts"]), final=fields["final"], metadata=fields["metadata"])


def _decode_tool_results(results: list[dict[str, Any]]) -> list[ToolResultEvent]:
    return [
        ToolResultEvent.from_dict(result, field_decoders={"result": _decode_text_tool_result}) for result in results
    ]


async def _history_from_json(stream: MemoryStream, events: list[BaseEvent]) -> list[BaseEvent]:
    log = EventLogWriter(MemoryKnowledgeStore())
    await log.persist(stream.id, events)
    records = await log.load(stream.id)
    # Select schemas from the trusted in-process fixture, not from wire labels.
    schemas = {f"{type(event).__module__}.{type(event).__qualname__}": type(event) for event in events}
    return [
        schemas[record.type_name].from_dict(
            record.data,
            field_decoders={
                "parts": _decode_text_parts,
                "result": _decode_text_tool_result,
                "results": _decode_tool_results,
            },
        )
        for record in records
    ]


async def _count_work_events(stream: MemoryStream) -> int:
    work_events = stream.history.where(ModelRequest | ModelResponse | ToolCallsEvent | ToolResultsEvent)
    return await work_events.where(~ClientToolHandoff).count()


class TestAggregateTrigger:
    def test_defaults(self) -> None:
        trigger = AggregateTrigger()
        assert trigger.every_n_turns == 0
        assert trigger.every_n_events == 0
        assert trigger.on_end is False

    def test_custom_values(self) -> None:
        trigger = AggregateTrigger(every_n_turns=5, every_n_events=50, on_end=True)
        assert trigger.every_n_turns == 5
        assert trigger.every_n_events == 50
        assert trigger.on_end is True


class TestConversationSummaryAggregate:
    @pytest.mark.asyncio
    async def test_writes_timestamped_summary(self) -> None:
        """Summary files should be prefixed with a timestamp for chronological sorting."""
        strategy = ConversationSummaryAggregate(
            config=TestConfig(
                ModelResponse(
                    ModelMessage("This conversation covered X and Y."),
                    usage=Usage(prompt_tokens=100, completion_tokens=50),
                )
            ),
        )
        store = MemoryKnowledgeStore()
        stream = MemoryStream()
        ctx = Context(stream=stream)
        events: list[BaseEvent] = [ModelRequest([TextInput("hello")]), ModelRequest([TextInput("world")])]

        await strategy.aggregate(events, ctx, store)

        entries = await store.list("/memory/conversations/")
        assert len(entries) == 1
        filename = entries[0]
        # Filename should start with a timestamp: YYYYMMDDTHHmmss_
        assert filename[8] == "T"  # ISO date separator
        assert filename[15] == "_"  # separator before stream ID
        assert filename.endswith(".md")

    @pytest.mark.asyncio
    async def test_skips_empty_events(self) -> None:
        mock_config = MagicMock()
        strategy = ConversationSummaryAggregate(config=mock_config)
        store = MemoryKnowledgeStore()
        ctx = Context(stream=MemoryStream())

        await strategy.aggregate([], ctx, store)

        entries = await store.list("/memory/conversations/")
        assert len(entries) == 0

    @pytest.mark.asyncio
    async def test_stores_usage(self) -> None:
        strategy = ConversationSummaryAggregate(
            config=TestConfig(ModelResponse(ModelMessage("Summary"), usage=Usage(prompt_tokens=200))),
        )
        store = MemoryKnowledgeStore()
        ctx = Context(stream=MemoryStream())

        await strategy.aggregate([ModelRequest([TextInput("hi")])], ctx, store)

        assert strategy.last_usage == IsPartialDict({"prompt_tokens": 200})

    @pytest.mark.asyncio
    async def test_chronological_ordering_of_summaries(self) -> None:
        """Multiple summaries should sort chronologically by filename."""
        mock_response = MagicMock()
        mock_response.content = "Summary"
        mock_response.usage = {}

        mock_client = AsyncMock(return_value=mock_response)
        mock_config = MagicMock()
        mock_config.create.return_value = mock_client

        strategy = ConversationSummaryAggregate(config=mock_config)
        store = MemoryKnowledgeStore()

        # Write two summaries with different streams
        stream1 = MemoryStream()
        ctx1 = Context(stream=stream1)
        with patch("ag2.aggregate.datetime") as mock_dt:
            mock_dt.now.return_value.strftime.return_value = "20260101T120000"
            mock_dt.side_effect = None
            await strategy.aggregate([ModelRequest([TextInput("first")])], ctx1, store)

        stream2 = MemoryStream()
        ctx2 = Context(stream=stream2)
        with patch("ag2.aggregate.datetime") as mock_dt:
            mock_dt.now.return_value.strftime.return_value = "20260201T120000"
            mock_dt.side_effect = None
            await strategy.aggregate([ModelRequest([TextInput("second")])], ctx2, store)

        entries = await store.list("/memory/conversations/")
        assert len(entries) == 2
        # Alphabetical sort == chronological sort because of timestamp prefix
        assert entries[0] < entries[1]
        assert entries[0].startswith("20260101")
        assert entries[1].startswith("20260201")


class TestWorkingMemoryAggregate:
    @pytest.mark.asyncio
    async def test_writes_working_memory(self) -> None:
        strategy = WorkingMemoryAggregate(
            config=TestConfig(
                ModelResponse(ModelMessage("Updated working memory content."), usage=Usage(prompt_tokens=100))
            ),
        )
        store = MemoryKnowledgeStore()
        ctx = Context(stream=MemoryStream())

        await strategy.aggregate([ModelRequest([TextInput("hi")])], ctx, store)

        content = await store.read("/memory/working.md")
        assert content == "Updated working memory content."

    @pytest.mark.asyncio
    async def test_merges_with_existing(self) -> None:
        """Should pass existing working memory to LLM for merging."""
        mock_response = MagicMock()
        mock_response.content = "Merged memory."
        mock_response.usage = {}

        mock_client = AsyncMock(return_value=mock_response)
        mock_config = MagicMock()
        mock_config.create.return_value = mock_client

        strategy = WorkingMemoryAggregate(config=mock_config)
        store = MemoryKnowledgeStore()
        await store.write("/memory/working.md", "Existing context about project X.")
        ctx = Context(stream=MemoryStream())

        await strategy.aggregate([ModelRequest([TextInput("update")])], ctx, store)

        # Verify the LLM was called with existing memory in the prompt
        call_args = mock_client.call_args
        prompt_event = call_args[0][0][0]
        assert any(
            isinstance(inp, TextInput) and "Existing context about project X." in inp.content
            for inp in prompt_event.parts
        )

        content = await store.read("/memory/working.md")
        assert content == "Merged memory."

    @pytest.mark.asyncio
    async def test_skips_empty_events(self) -> None:
        mock_config = MagicMock()
        strategy = WorkingMemoryAggregate(config=mock_config)
        store = MemoryKnowledgeStore()
        ctx = Context(stream=MemoryStream())

        await strategy.aggregate([], ctx, store)
        assert await store.read("/memory/working.md") is None

    @pytest.mark.asyncio
    async def test_custom_prompt_template_is_used(self) -> None:
        """A user-supplied prompt= template replaces the default verbatim."""
        mock_response = MagicMock()
        mock_response.content = "lessons"
        mock_response.usage = {}
        mock_client = AsyncMock(return_value=mock_response)
        mock_config = MagicMock()
        mock_config.create.return_value = mock_client

        strategy = WorkingMemoryAggregate(
            config=mock_config,
            prompt=("Track tactics, not facts. Existing notes:\n{existing}\n---\nRound:\n{events}"),
        )
        store = MemoryKnowledgeStore()
        await store.write("/memory/working.md", "prior tactics")
        ctx = Context(stream=MemoryStream())

        await strategy.aggregate([ModelRequest([TextInput("hi")])], ctx, store)

        prompt_event = mock_client.call_args[0][0][0]
        rendered = next(inp.content for inp in prompt_event.parts if isinstance(inp, TextInput))
        assert "Track tactics, not facts." in rendered
        assert "prior tactics" in rendered
        # The default journal-style phrasing must not leak in.
        assert "Preserve important existing context" not in rendered

    @pytest.mark.asyncio
    async def test_custom_prompt_with_literal_braces_is_used(self) -> None:
        """Literal braces (e.g. a JSON example) are not format placeholders."""
        mock_response = MagicMock()
        mock_response.content = "lessons"
        mock_response.usage = {}
        mock_client = AsyncMock(return_value=mock_response)
        mock_config = MagicMock()
        mock_config.create.return_value = mock_client

        strategy = WorkingMemoryAggregate(
            config=mock_config,
            prompt=('Reply as {"k": 1}. Existing:\n{existing}\n---\nRound:\n{events}'),
        )
        store = MemoryKnowledgeStore()
        await store.write("/memory/working.md", "prior tactics")
        ctx = Context(stream=MemoryStream())

        await strategy.aggregate([ModelRequest([TextInput("hi")])], ctx, store)

        prompt_event = mock_client.call_args[0][0][0]
        rendered = next(inp.content for inp in prompt_event.parts if isinstance(inp, TextInput))
        assert '{"k": 1}' in rendered
        assert "prior tactics" in rendered

    @pytest.mark.asyncio
    async def test_falls_back_to_existing_on_empty_response(self) -> None:
        mock_response = MagicMock()
        mock_response.content = ""  # LLM returns empty
        mock_response.usage = {}

        mock_client = AsyncMock(return_value=mock_response)
        mock_config = MagicMock()
        mock_config.create.return_value = mock_client

        strategy = WorkingMemoryAggregate(config=mock_config)
        store = MemoryKnowledgeStore()
        await store.write("/memory/working.md", "Existing content.")
        ctx = Context(stream=MemoryStream())

        await strategy.aggregate([ModelRequest([TextInput("update")])], ctx, store)

        # Should fall back to existing content when LLM returns empty
        content = await store.read("/memory/working.md")
        assert content == "Existing content."


class TestConversationSummaryStreamId:
    @pytest.mark.asyncio
    async def test_filename_uses_full_stream_id(self) -> None:
        """The summary filename must contain the full stream UUID, not a prefix."""
        store = MemoryKnowledgeStore()
        stream = MemoryStream()
        ctx = Context(stream=stream)
        full_id = str(stream.id)

        mock_response = MagicMock()
        mock_response.content = "summary"
        mock_response.usage = {}
        mock_client = AsyncMock(return_value=mock_response)
        mock_config = MagicMock()
        mock_config.create.return_value = mock_client

        agg = ConversationSummaryAggregate(config=mock_config)
        await agg.aggregate([ModelRequest([TextInput("hello")])], ctx, store)

        entries = await store.list("/memory/conversations/")
        assert len(entries) == 1
        assert full_id in entries[0]


class _RecordingAggregate:
    """In-process AggregateStrategy that records calls without LLM traffic."""

    def __init__(self) -> None:
        self.calls = 0
        self.last_usage: dict = {}

    async def aggregate(self, events, context, store) -> None:
        self.calls += 1
        await store.write(f"/memory/runs/{self.calls}.md", "rolled up")


@pytest.mark.asyncio
class TestAggregationWiredOnAgent:
    """End-to-end behaviour of the aggregation middleware on an Agent."""

    async def test_on_end_fires_once_per_ask(self) -> None:
        store = MemoryKnowledgeStore()
        strategy = _RecordingAggregate()
        stream = MemoryStream()
        completions: list[AggregationCompleted] = []
        stream.where(AggregationCompleted).subscribe(lambda e: completions.append(e))

        agent = Agent(
            "roller",
            config=TestConfig(ModelResponse(ModelMessage("done"))),
            plugins=[
                KnowledgePlugin(
                    store=store,
                    aggregate=strategy,
                    aggregate_trigger=AggregateTrigger(on_end=True),
                )
            ],
        )
        await agent.ask("go", stream=stream)

        assert strategy.calls == 1
        assert len(completions) == 1
        assert completions[0].agent == "roller"

    async def test_completion_reports_the_summarization_usage_as_a_dict(self) -> None:
        stream = MemoryStream()
        completions: list[AggregationCompleted] = []
        stream.where(AggregationCompleted).subscribe(lambda e: completions.append(e))

        agent = Agent(
            "roller",
            config=TestConfig(ModelResponse(ModelMessage("done"))),
            plugins=[
                KnowledgePlugin(
                    store=MemoryKnowledgeStore(),
                    aggregate=ConversationSummaryAggregate(
                        config=TestConfig(ModelResponse(ModelMessage("Summary"), usage=Usage(total_tokens=30))),
                    ),
                    aggregate_trigger=AggregateTrigger(on_end=True),
                )
            ],
        )
        await agent.ask("go", stream=stream)

        assert completions == [HasAttributes(llm_calls=1, usage=IsPartialDict({"total_tokens": 30}))]

    async def test_on_end_does_not_double_fire_with_other_triggers(self) -> None:
        """``on_end=True`` plus ``every_n_turns=1`` still aggregates once per ask."""
        store = MemoryKnowledgeStore()
        strategy = _RecordingAggregate()
        agent = Agent(
            "once",
            config=TestConfig(ModelResponse(ModelMessage("ok"))),
            plugins=[
                KnowledgePlugin(
                    store=store,
                    aggregate=strategy,
                    aggregate_trigger=AggregateTrigger(every_n_turns=1, on_end=True),
                )
            ],
        )
        await agent.ask("go")

        assert strategy.calls == 1

    async def test_every_n_events_counts_work_events_not_telemetry(self) -> None:
        """every_n_events must ignore telemetry (UsageEvent) on the stream.

        A usage-carrying turn persists ModelRequest + UsageEvent + ModelResponse
        (3 events) but only 2 are conversational. With every_n_events=3 the
        crossings are at 3 and 6 -> asks 2 and 3 fire, not every ask.
        """
        store = MemoryKnowledgeStore()
        strategy = _RecordingAggregate()
        stream = MemoryStream()
        completions: list[AggregationCompleted] = []
        stream.where(AggregationCompleted).subscribe(lambda e: completions.append(e))

        usage = Usage(prompt_tokens=5, completion_tokens=3, total_tokens=8)
        agent = Agent(
            "counter",
            config=TestConfig(*(ModelResponse(ModelMessage("ok"), usage=usage) for _ in range(4))),
            plugins=[
                KnowledgePlugin(
                    store=store,
                    aggregate=strategy,
                    aggregate_trigger=AggregateTrigger(every_n_events=3, on_end=False),
                )
            ],
        )

        r = await agent.ask("a", stream=stream)
        r = await r.ask("b")
        r = await r.ask("c")
        await r.ask("d")

        assert strategy.calls == 2
        assert len(completions) == 2

    @pytest.mark.parametrize("persist_all", [False, True])
    @pytest.mark.parametrize(
        ("trigger", "expected_calls"),
        [
            (AggregateTrigger(every_n_events=4), 1),
            (AggregateTrigger(every_n_events=5), 1),
            (AggregateTrigger(every_n_events=7), 0),  # Only 6 work events; the handoff does not count.
            (AggregateTrigger(on_end=True), 1),
        ],
    )
    async def test_aggregation_waits_for_client_tool_result(
        self, persist_all: bool, trigger: AggregateTrigger, expected_calls: int
    ) -> None:
        local = ToolCallEvent(name="local")
        remote = ToolCallEvent(name="remote")
        stream = MemoryStream(persist_all=persist_all)
        agent, summary = _agent_with_mixed_tools(TestConfig([local, remote]), trigger)

        await agent.ask("Call both tools", stream=stream)
        assert summary.calls == []

        history = list(await stream.history.get_events())
        result = ToolResultsEvent([ToolResultEvent.from_call(remote, "indigo")])
        await agent.resume(*history, result, config=TestConfig("Done."))
        assert len(summary.calls) == expected_calls

    @pytest.mark.parametrize("persist_all", [False, True])
    @pytest.mark.parametrize("origin", ["service", "user"])
    @pytest.mark.parametrize(
        ("trigger", "first_turn_calls"),
        [(AggregateTrigger(every_n_events=8), 0), (AggregateTrigger(on_end=True), 1)],
    )
    async def test_aggregation_waits_for_logical_turn_after_two_handoffs(
        self, persist_all: bool, origin: RequestOrigin, trigger: AggregateTrigger, first_turn_calls: int
    ) -> None:
        first_remote = ToolCallEvent(name="remote")
        second_remote = ToolCallEvent(name="remote")
        stream = MemoryStream(persist_all=persist_all)
        model = TrackingConfig(
            TestConfig(
                "First answer.",
                [ToolCallEvent(name="local"), first_remote],
                "Answer before inbox.",
                [ToolCallEvent(name="local"), second_remote],
                "Done.",
                persistent=True,
            )
        )
        agent, summary = _agent_with_mixed_tools(model, trigger)
        stream.where(ModelResponse).subscribe(partial(_queue_follow_up, origin))

        await agent.ask("First question", stream=stream)
        assert len(summary.calls) == first_turn_calls
        first = await agent.ask("Call both tools", stream=stream)
        assert isinstance(first.response, ClientToolHandoff)
        assert first.response.tool_calls == ToolCallsEvent([first_remote])
        assert len(summary.calls) == first_turn_calls

        # At the follow-up, the turn has already crossed 8 work events. Its
        # second handoff must not reset that baseline or aggregate prematurely.
        first_result = ToolResultsEvent([ToolResultEvent.from_call(first_remote, "indigo")])
        second = await agent.resume(*await stream.history.get_events(), first_result, stream=stream)
        assert isinstance(second.response, ClientToolHandoff)
        assert second.response.tool_calls == ToolCallsEvent([second_remote])
        follow_up = model.calls[-1].messages[-1]
        assert isinstance(follow_up, ModelRequest) and not isinstance(follow_up, DrainedModelRequest)
        assert follow_up.parts == [TextInput("follow-up")]
        assert follow_up.origin == origin
        assert len(summary.calls) == first_turn_calls

        # The last resume needs only the recorded trajectory, not the old stream.
        history = await _history_from_json(stream, list(await stream.history.get_events()))
        second_result = ToolResultsEvent([ToolResultEvent.from_call(second_remote, "violet")])
        reply = await agent.resume(*history, second_result, stream=MemoryStream(persist_all=persist_all))
        assert reply.body == "Done."
        assert len(model.calls) == 5
        assert len(summary.calls) == first_turn_calls + 1

    @pytest.mark.parametrize("persist_all", [False, True])
    @pytest.mark.parametrize("restore_history", [False, True])
    @pytest.mark.parametrize("client_resume_fails", [False, True])
    async def test_crossed_event_threshold_is_aggregated_once_across_two_handoffs(
        self, persist_all: bool, restore_history: bool, client_resume_fails: bool
    ) -> None:
        stream = MemoryStream(persist_all=persist_all)
        first_remote, second_remote = ToolCallEvent(name="remote"), ToolCallEvent(name="remote")
        model = TestConfig(
            "First answer.",
            "Second answer.",
            [ToolCallEvent(name="local"), first_remote],
            [ToolCallEvent(name="local"), second_remote],
            "Done.",
            persistent=True,
        )
        agent, summary = _agent_with_mixed_tools(model, AggregateTrigger(every_n_events=8))
        await agent.ask("First question", stream=stream)
        await agent.ask("Second question", stream=stream)

        first = await agent.ask("Call both tools", stream=stream)
        assert isinstance(first.response, ClientToolHandoff)
        assert await _count_work_events(stream) == 8
        assert summary.calls == []

        first_result = ToolResultsEvent([ToolResultEvent.from_call(first_remote, "indigo")])
        second = await agent.resume(*await stream.history.get_events(), first_result, stream=stream)
        assert isinstance(second.response, ClientToolHandoff)
        assert await _count_work_events(stream) == 12
        assert summary.calls == []

        second_result = ToolResultsEvent([ToolResultEvent.from_call(second_remote, "violet")])
        history = list(await stream.history.get_events())
        if client_resume_fails:
            with pytest.raises(RuntimeError, match="model failed after client result"):
                await agent.resume(
                    *history,
                    second_result,
                    stream=stream,
                    config=TestConfig(RuntimeError("model failed after client result")),
                )
            assert await _count_work_events(stream) == 13
            assert len(summary.calls) == 1

            # Retry from the saved result, not from later telemetry in persist_all mode.
            history = list(await stream.history.get_events())
            history = history[: history.index(second_result) + 1]
        else:
            history.append(second_result)

        if restore_history:
            history = await _history_from_json(stream, history)
            stream = MemoryStream(persist_all=persist_all)

        reply = await agent.resume(*history, stream=stream)
        assert reply.body == "Done."
        assert await _count_work_events(stream) == 14
        assert len(summary.calls) == 1  # No new crossing between 8 and 14.

        await agent.ask("Next question", stream=stream, config=TestConfig("Next answer."))
        assert await _count_work_events(stream) == 16
        assert len(summary.calls) == 2

    @pytest.mark.parametrize("persist_all", [False, True])
    async def test_queued_input_does_not_count_as_another_turn(self, persist_all: bool) -> None:
        remote = ToolCallEvent(name="remote")
        stream = MemoryStream(persist_all=persist_all)
        model = TrackingConfig(
            TestConfig("First answer.", [ToolCallEvent(name="local"), remote], "Done.", persistent=True)
        )
        agent, summary = _agent_with_mixed_tools(model, AggregateTrigger(every_n_turns=2))

        await agent.ask("First question", stream=stream)
        paused = await agent.ask("Call both tools", stream=stream)
        assert isinstance(paused.response, ClientToolHandoff)
        assert paused.response.tool_calls == ToolCallsEvent([remote])
        assert summary.calls == []

        stream.enqueue("follow-up")
        result = ToolResultsEvent([ToolResultEvent.from_call(remote, "indigo")])
        reply = await agent.resume(*await stream.history.get_events(), result, stream=stream)
        assert reply.body == "Done."
        assert len(model.calls) == 3
        assert model.calls[-1].messages[-1] == DrainedModelRequest([TextInput("follow-up")])
        assert len(summary.calls) == 1

    @pytest.mark.parametrize("persist_all", [False, True])
    @pytest.mark.parametrize("origin", ["service", "user"])
    async def test_inbox_drained_after_text_reply_does_not_start_a_turn(
        self, persist_all: bool, origin: RequestOrigin
    ) -> None:
        stream = MemoryStream(persist_all=persist_all)
        stream.where(ModelResponse).subscribe(partial(_queue_follow_up, origin))
        model = TestConfig("Answer before inbox.", "Follow-up answer.", "Done.", persistent=True)
        agent, summary = _agent_with_mixed_tools(model, AggregateTrigger(every_n_turns=2))

        reply = await agent.ask("First question", stream=stream)
        assert reply.body == "Follow-up answer."
        assert summary.calls == []

        await agent.ask("Second question", stream=stream)
        assert len(summary.calls) == 1

    @pytest.mark.parametrize("request_type, expected_calls", [(ModelRequest, 1), (DrainedModelRequest, 0)])
    async def test_restoring_pickled_requests_without_turn_marker(
        self, request_type: type[ModelRequest], expected_calls: int
    ) -> None:
        legacy_request = request_type([TextInput("Old input")])
        del vars(legacy_request)["starts_turn"]  # Match the saved state from before this field existed.
        restored = pickle.loads(pickle.dumps(legacy_request))  # noqa: S301
        stream = MemoryStream()
        await stream.history.replace([restored, ModelResponse(ModelMessage("Old answer"))])
        agent, summary = _agent_with_mixed_tools(TestConfig("Done."), AggregateTrigger(every_n_turns=2))

        await agent.ask("New input", stream=stream)

        assert len(summary.calls) == expected_calls

    @pytest.mark.parametrize("answers_client_call", [False, True])
    async def test_only_pending_client_result_restores_event_threshold_on_error(
        self, answers_client_call: bool
    ) -> None:
        local = ToolCallEvent(name="local")
        remote = ToolCallEvent(name="remote")
        stream = MemoryStream()
        agent, summary = _agent_with_mixed_tools(TestConfig([local, remote]), AggregateTrigger(every_n_events=4))
        paused = await agent.ask("Call both tools", stream=stream)
        assert isinstance(paused.response, ClientToolHandoff)
        assert summary.calls == []

        # Re-supplying the local result does not answer the pending client call.
        call = remote if answers_client_call else local
        result = ToolResultsEvent([ToolResultEvent.from_call(call, "indigo")])
        with pytest.raises(RuntimeError, match="model failed"):
            await agent.resume(
                *await stream.history.get_events(), result, config=TestConfig(RuntimeError("model failed"))
            )
        assert len(summary.calls) == int(answers_client_call)

    @pytest.mark.parametrize("persist_all", [False, True])
    async def test_retry_after_local_tool_model_error_does_not_repeat_event_threshold(self, persist_all: bool) -> None:
        stream = MemoryStream(persist_all=persist_all)
        failed_model = TestConfig(ToolCallEvent(name="local"), RuntimeError("model failed"))
        agent, summary = _agent_with_mixed_tools(failed_model, AggregateTrigger(every_n_events=3))

        with pytest.raises(RuntimeError, match="model failed"):
            await agent.ask("Call the local tool", stream=stream)
        assert len(summary.calls) == 1

        history = await _history_through_first_tool_results(stream)
        reply = await agent.resume(*history, stream=stream, config=TestConfig("Done."))
        assert reply.body == "Done."
        assert len(summary.calls) == 1

    @pytest.mark.parametrize("persist_all", [False, True])
    @pytest.mark.parametrize("restore_history", [False, True])
    async def test_handoff_during_retry_does_not_repeat_an_already_crossed_threshold(
        self, persist_all: bool, restore_history: bool
    ) -> None:
        stream = MemoryStream(persist_all=persist_all)
        remote = ToolCallEvent(name="remote")
        agent, summary = _agent_with_mixed_tools(TestConfig("Done."), AggregateTrigger(every_n_events=7))

        await agent.ask("First question", stream=stream)
        await agent.ask("Second question", stream=stream)
        assert summary.calls == []

        failure = TestConfig(ToolCallEvent(name="local"), RuntimeError("model failed"))
        with pytest.raises(RuntimeError, match="model failed"):
            await agent.ask("Call the local tool", stream=stream, config=failure)
        assert await _count_work_events(stream) == 8
        assert len(summary.calls) == 1

        history = await _history_through_first_tool_results(stream)
        mixed_batch = TestConfig([ToolCallEvent(name="local"), remote])
        paused = await agent.resume(*history, stream=stream, config=mixed_batch)
        assert isinstance(paused.response, ClientToolHandoff)
        assert len(summary.calls) == 1

        if restore_history:
            history = await _history_from_json(stream, list(await stream.history.get_events()))
            stream = MemoryStream(persist_all=persist_all)
        else:
            history = list(await stream.history.get_events())
        result = ToolResultsEvent([ToolResultEvent.from_call(remote, "indigo")])
        reply = await agent.resume(*history, result, stream=stream)
        assert reply.body == "Done."
        assert await _count_work_events(stream) == 13
        assert len(summary.calls) == 1

        # Append just the request so the test cannot pass by reaching 15 events.
        with pytest.raises(RuntimeError, match="model failed at 14"):
            await agent.ask("Next question", stream=stream, config=TestConfig(RuntimeError("model failed at 14")))
        assert await _count_work_events(stream) == 14
        assert len(summary.calls) == 2

    async def test_on_end_runs_even_when_turn_raises(self) -> None:
        """If the LLM call errors, ``on_end`` aggregation still fires.

        TestConfig with no canned responses raises on the first call,
        simulating a failed turn.
        """
        store = MemoryKnowledgeStore()
        strategy = _RecordingAggregate()
        agent = Agent(
            "boom",
            config=TestConfig(),
            plugins=[
                KnowledgePlugin(
                    store=store,
                    aggregate=strategy,
                    aggregate_trigger=AggregateTrigger(on_end=True),
                )
            ],
        )

        with pytest.raises(Exception):
            await agent.ask("go")

        assert strategy.calls == 1


class _RaisingAggregate:
    """AggregateStrategy that always raises — for failure-path tests."""

    last_usage: dict = {}

    async def aggregate(self, events, context, store) -> None:
        raise RuntimeError("aggregate boom")


@pytest.mark.asyncio
class TestAggregationLifecycleEvents:
    """Started + Failed events must reach the stream so failures are observable
    without configuring Python logging."""

    async def test_started_event_fires_before_strategy_runs(self) -> None:
        store = MemoryKnowledgeStore()
        stream = MemoryStream()
        started: list[AggregationStarted] = []
        stream.where(AggregationStarted).subscribe(lambda e: started.append(e))

        agent = Agent(
            "lifecycle",
            config=TestConfig(ModelResponse(ModelMessage("ok"))),
            plugins=[
                KnowledgePlugin(
                    store=store,
                    aggregate=_RecordingAggregate(),
                    aggregate_trigger=AggregateTrigger(on_end=True),
                )
            ],
        )
        await agent.ask("go", stream=stream)

        assert len(started) == 1
        assert started[0].agent == "lifecycle"
        assert started[0].strategy == "_RecordingAggregate"

    async def test_failed_event_fires_when_strategy_raises(self) -> None:
        store = MemoryKnowledgeStore()
        stream = MemoryStream()
        failures: list[AggregationFailed] = []
        completions: list[AggregationCompleted] = []
        stream.where(AggregationFailed).subscribe(lambda e: failures.append(e))
        stream.where(AggregationCompleted).subscribe(lambda e: completions.append(e))

        agent = Agent(
            "broken-aggregator",
            config=TestConfig(ModelResponse(ModelMessage("ok"))),
            plugins=[
                KnowledgePlugin(
                    store=store,
                    aggregate=_RaisingAggregate(),
                    aggregate_trigger=AggregateTrigger(on_end=True),
                )
            ],
        )

        # The turn itself must succeed — only the aggregation failed.
        await agent.ask("go", stream=stream)

        assert len(failures) == 1
        assert failures[0].agent == "broken-aggregator"
        assert failures[0].strategy == "_RaisingAggregate"
        assert failures[0].error_type == "RuntimeError"
        assert "aggregate boom" in failures[0].error
        assert completions == []
