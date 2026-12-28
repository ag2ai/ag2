# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from collections import UserList
from collections.abc import Iterator, Sequence
from typing import Annotated

import pytest

from ag2 import Agent, Context, DataInput, ImageInput, Inject, MemoryStream, TextInput
from ag2.assembly import AssemblerMiddleware
from ag2.compact import CompactTrigger, SummarizeCompact, TailWindowCompact
from ag2.events import (
    BaseEvent,
    BinaryInput,
    BuiltinToolCallEvent,
    BuiltinToolResultEvent,
    Input,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    StatusObservation,
    ToolCallEvent,
    ToolCallsEvent,
    ToolResult,
    ToolResultEvent,
    ToolResultsEvent,
    Usage,
    UsageEvent,
    estimated_tokens,
    is_conversational,
)
from ag2.history import MemoryStorage
from ag2.knowledge import KnowledgePlugin, MemoryKnowledgeStore
from ag2.middleware import Middleware, RetryMiddleware, TokenLimiter, statusbar_middleware
from ag2.middleware.base import MiddlewareFactory
from ag2.plugin import Plugin
from ag2.policies import ConversationPolicy, SlidingWindowPolicy
from ag2.testing import Gate, TestConfig, TrackingConfig
from test._helpers import DurableReasoning, ProviderTurnState
from test.middleware._helpers import advance, supplied_status


@statusbar_middleware(persist=True)
def progress(context: Context) -> TextInput:
    return TextInput(f"progress:{context.variables.get('step', 0)}")


@statusbar_middleware
def dynamic_progress(context: Context) -> TextInput:
    return TextInput(f"dynamic:{context.variables.get('step', 0)}")


@pytest.fixture
def chosen_status() -> MiddlewareFactory:
    return statusbar_middleware(supplied_status, persist=True)


@pytest.mark.asyncio
class TestPersistentStatus:
    @pytest.mark.parametrize(
        ("middleware", "first", "later"),
        [
            ([progress], ("progress:0",), ("progress:1",)),
            ([progress, dynamic_progress], ("progress:0", "dynamic:0"), ("progress:1", "dynamic:1")),
            ([dynamic_progress, progress], ("dynamic:0", "progress:0"), ("dynamic:1", "progress:1")),
        ],
        ids=["persistent-only", "persistent-first", "dynamic-first"],
    )
    async def test_only_persistent_status_accumulates_in_wrapper_order(
        self, middleware: list[MiddlewareFactory], first: tuple[str, ...], later: tuple[str, ...]
    ) -> None:
        config = TrackingConfig(TestConfig(ToolCallEvent("advance"), "done", "continued"))
        agent = Agent("status", config=config, middleware=middleware, tools=[advance])

        reply = await agent.ask("start")
        await reply.ask("continue")

        assert [call.input_texts for call in config.calls] == [
            ("start", *first),
            ("start", "progress:0", *later),
            ("start", "progress:0", "progress:1", "continue", *later),
        ]
        assert await reply.history.where(ModelRequest).all() == [
            ModelRequest([TextInput("start")]),
            ModelRequest([TextInput("continue")]),
        ]
        retained = await reply.history.where(StatusObservation).all()
        assert retained == [
            StatusObservation([TextInput(f"progress:{step}")], source=f"{__name__}.progress") for step in (0, 1, 1)
        ]
        assert all(not is_conversational(event) and not isinstance(event, ModelRequest) for event in retained)
        assert all("dynamic:" not in str(event) for event in await reply.history.get_events())
        last = config.calls[-1]
        views = [event for event in last.messages if not is_conversational(event)]
        for view, text in zip(views, ("progress:0", "progress:1", *later), strict=True):
            assert isinstance(view, ModelRequest) and view.parts == [TextInput(text)]

    @pytest.mark.parametrize("skip", [None, [], ()])
    async def test_skipping_an_update_keeps_previous_observations(
        self, chosen_status: MiddlewareFactory, skip: Sequence[Input] | None
    ) -> None:
        config = TrackingConfig(TestConfig("one", "two"))
        agent = Agent("status", config=config, middleware=[chosen_status])

        reply = await agent.ask("start", dependencies={"value": TextInput("saved")})
        await reply.ask("continue", dependencies={"value": skip})

        assert [call.input_texts for call in config.calls] == [("start", "saved"), ("start", "saved", "continue")]
        assert await reply.history.where(StatusObservation).count() == 1

    @pytest.mark.parametrize(
        ("middleware", "plugins"),
        [([progress], []), ([], [Plugin(middleware=[progress])])],
        ids=["direct", "plugin"],
    )
    async def test_outlives_invocation_scope(self, middleware: list[MiddlewareFactory], plugins: list[Plugin]) -> None:
        config = TrackingConfig(TestConfig("one", "two"))
        assembler = Middleware(AssemblerMiddleware, policies=[ConversationPolicy()])
        agent = Agent("status", config=config, middleware=[assembler])

        reply = await agent.ask("start", middleware=middleware, plugins=plugins)
        await reply.ask("continue")

        initial = ("start", "progress:0")
        assert [call.input_texts for call in config.calls] == [initial, (*initial, "continue")]
        assert await reply.history.where(StatusObservation).count() == 1

    async def test_new_conversation_has_no_old_status_trail(self) -> None:
        config = TrackingConfig(TestConfig("one", "two"))
        agent = Agent("status", config=config, middleware=[progress])

        await agent.ask("start", variables={"step": 9})
        await agent.ask("fresh")

        assert [call.input_texts for call in config.calls] == [("start", "progress:9"), ("fresh", "progress:0")]

    async def test_retry_reuses_one_saved_observation_per_logical_call(self) -> None:
        config = TrackingConfig(TestConfig(TimeoutError("retry"), ToolCallEvent("advance"), "done"))
        retry = RetryMiddleware(max_retries=1, retry_on=(TimeoutError,))
        agent = Agent("status", config=config, tools=[advance], middleware=[progress, retry])

        reply = await agent.ask("start")

        initial = ("start", "progress:0")
        assert [call.input_texts for call in config.calls] == [initial, initial, (*initial, "progress:1")]
        assert await reply.history.where(StatusObservation).count() == 2

    async def test_preserves_usage_without_adding_records(self) -> None:
        config = TestConfig(
            ModelResponse(ModelMessage("one"), usage=Usage(total_tokens=7)),
            ModelResponse(ModelMessage("two"), usage=Usage(total_tokens=11)),
        )
        agent = Agent("status", config=config, middleware=[progress])
        reply = await agent.ask("start")
        await reply.ask("continue")

        report = await reply.usage()

        assert report.total == Usage(total_tokens=18)
        assert len(report.records) == 2
        assert await reply.history.where(UsageEvent).count() == 2


def decode_parts(parts: list[dict[str, object]]) -> list[Input]:
    decoders = {f"{cls.__module__}.{cls.__qualname__}": cls for cls in (TextInput, DataInput, BinaryInput)}
    decoded: list[Input] = []
    for part in parts:
        kind = part["__event__"]
        assert isinstance(kind, str)
        decoded.append(decoders[kind].from_dict(part))
    return decoded


class JsonStorage(MemoryStorage):
    def __init__(self) -> None:
        super().__init__()
        self.observation_saves = 0

    async def save_event(self, event: BaseEvent, context: Context) -> None:
        if isinstance(event, StatusObservation):
            self.observation_saves += 1
        data = json.loads(json.dumps(event.to_dict()))
        restored = type(event).from_dict(data, field_decoders={"parts": decode_parts})
        await super().save_event(restored, context)


class ChangingParts(UserList[object]):
    """An invalid part appears if the callback result is read twice."""

    def __iter__(self) -> Iterator[object]:
        parts, self.data = self.data, ["unvalidated"]
        return iter(parts)


@pytest.mark.asyncio
class TestStoredSnapshots:
    async def test_round_trip_replays_parts_and_identity_without_resaving(
        self, chosen_status: MiddlewareFactory
    ) -> None:
        storage = JsonStorage()
        stream = MemoryStream(storage=storage)
        config = TrackingConfig(TestConfig("one", "two"))
        agent = Agent("status", config=config)
        parts: list[Input] = [
            TextInput("saved", metadata={"labels": ["original"]}),
            DataInput({"step": [1]}),
            ImageInput(data=b"png", media_type="image/png"),
        ]

        await agent.ask("start", stream=stream, middleware=[chosen_status], dependencies={"value": parts})
        reloaded = MemoryStream(storage=storage, id=stream.id)
        await agent.ask("resume", stream=reloaded)

        [retained] = await reloaded.history.where(StatusObservation).all()
        assert retained == StatusObservation(parts, source=f"{supplied_status.__module__}.supplied_status")
        assert not is_conversational(retained)
        _, replay = config.calls
        assert [event.parts for event in replay.messages if isinstance(event, ModelRequest)] == [
            [TextInput("start")],
            parts,
            [TextInput("resume")],
        ]
        assert storage.observation_saves == 1

    async def test_source_mutation_only_affects_later_snapshots(self, chosen_status: MiddlewareFactory) -> None:
        agent = Agent("status", config=TestConfig("one", "two"), middleware=[chosen_status])
        steps, labels = ["queued"], ["original"]
        parts: list[Input] = [DataInput({"steps": steps}, metadata={"labels": labels})]

        reply = await agent.ask("start", dependencies={"value": parts})
        steps.append("done")
        labels.append("changed")
        parts.append(TextInput("extra"))
        await reply.ask("continue")

        retained = await reply.history.where(StatusObservation).all()
        assert [event.parts for event in retained] == [
            [DataInput({"steps": ["queued"]}, metadata={"labels": ["original"]})],
            [
                DataInput({"steps": ["queued", "done"]}, metadata={"labels": ["original", "changed"]}),
                TextInput("extra"),
            ],
        ]

    async def test_stateful_sequence_saves_exactly_the_validated_parts(self, chosen_status: MiddlewareFactory) -> None:
        config = TrackingConfig(TestConfig("done"))
        agent = Agent("status", config=config, middleware=[chosen_status])

        reply = await agent.ask("start", dependencies={"value": ChangingParts([TextInput("validated")])})

        [retained] = await reply.history.where(StatusObservation).all()
        assert retained.parts == [TextInput("validated")]
        [call] = config.calls
        assert call.input_texts == ("start", "validated")


class RejectStatusStorage(MemoryStorage):
    async def save_event(self, event: BaseEvent, context: Context) -> None:
        if isinstance(event, StatusObservation):
            raise OSError("storage unavailable")
        await super().save_event(event, context)


@statusbar_middleware
async def wait_before_model(gate: Annotated[Gate, Inject()]) -> None:
    await gate.pause()


@pytest.mark.asyncio
class TestPublication:
    async def test_storage_failure_prevents_model_call(self) -> None:
        config = TrackingConfig(TestConfig("unreachable"))
        agent = Agent("status", config=config, middleware=[progress])
        stream = MemoryStream(storage=RejectStatusStorage())

        with pytest.raises(OSError, match="storage unavailable"):
            await agent.ask("start", stream=stream)

        assert config.calls == []
        assert await stream.history.where(StatusObservation).count() == 0

    @pytest.mark.parametrize(
        ("middleware", "error"),
        [
            ([progress], ValueError),
            ([RetryMiddleware(max_retries=1, retry_on=(TimeoutError,)), progress], TimeoutError),
        ],
        ids=["provider-failure", "publication-blocks-retry"],
    )
    async def test_provider_failure_keeps_one_committed_observation(
        self, middleware: list[MiddlewareFactory], error: type[Exception]
    ) -> None:
        config = TrackingConfig(TestConfig(error("provider failed"), "unreachable retry"))
        agent = Agent("status", config=config, middleware=middleware)
        stream = MemoryStream()

        with pytest.raises(error, match="provider failed"):
            await agent.ask("start", stream=stream)

        [retained] = await stream.history.where(StatusObservation).all()
        assert retained.parts == [TextInput("progress:0")]
        assert len(config.calls) == 1

    async def test_cancellation_keeps_prepared_observation(self) -> None:
        config = TrackingConfig(TestConfig("unreachable"))
        agent = Agent("status", config=config, middleware=[progress, wait_before_model])
        stream = MemoryStream()
        gate = Gate()
        async with asyncio.TaskGroup() as group:
            task = group.create_task(agent.ask("start", stream=stream, dependencies={"gate": gate}))
            await gate.wait_until_running()
            task.cancel()

        assert task.cancelled() and gate.cancelled
        [retained] = await stream.history.where(StatusObservation).all()
        assert retained.parts == [TextInput("progress:0")]
        assert config.calls == []


def large_status() -> TextInput:
    return TextInput("x" * 400)


def test_status_is_sized_as_model_input_while_telemetry_stays_free() -> None:
    assert estimated_tokens(StatusObservation([large_status()], source="fixture")) == 100
    assert estimated_tokens(UsageEvent(Usage(total_tokens=10))) == 0


@pytest.mark.asyncio
class TestHistoryReduction:
    @pytest.mark.parametrize(
        ("status", "trigger", "summaries"),
        [
            (statusbar_middleware(large_status, persist=True), CompactTrigger(max_tokens=50), 1),
            (progress, CompactTrigger(max_events=2), 0),
        ],
        ids=["tokens", "conversation"],
    )
    async def test_status_counts_toward_token_but_not_event_trigger(
        self, status: MiddlewareFactory, trigger: CompactTrigger, summaries: int
    ) -> None:
        summary = TrackingConfig(TestConfig("summary"))
        plugin = KnowledgePlugin(
            store=MemoryKnowledgeStore(), compact=SummarizeCompact(target=1, config=summary), compact_trigger=trigger
        )
        agent = Agent("status", config=TestConfig("done"), middleware=[status], plugins=[plugin])

        reply = await agent.ask("start")

        assert len(summary.calls) == summaries
        if not summaries:
            assert sum(is_conversational(event) for event in await reply.history.get_events()) == 2

    @pytest.mark.parametrize("persist", [False, True])
    async def test_token_limiter_budgets_status_sent_to_model(self, persist: bool) -> None:
        config = TrackingConfig(TestConfig("first answer", "second answer"))
        status = statusbar_middleware(large_status, persist=persist)
        agent = Agent("status", config=config, middleware=[status, TokenLimiter(max_tokens=50)])

        reply = await agent.ask("start")
        await reply.ask("continue")

        _, second = config.calls
        assert not any(isinstance(event, ModelResponse) for event in second.messages)
        assert second.input_texts[-2:] == ("continue", "x" * 400)

    async def test_retention_counts_conversation_and_removes_older_status(self) -> None:
        agent = Agent("status", config=TestConfig("one", "two", "three"), middleware=[progress])
        reply = await agent.ask("first")
        reply = await reply.ask("second")
        reply = await reply.ask("third")

        history = list(await reply.history.get_events())
        retained = await TailWindowCompact(target=2).compact(history, reply.context, None)

        assert [event for event in retained if is_conversational(event)] == [
            ModelRequest([TextInput("third")]),
            ModelResponse(ModelMessage("three")),
        ]
        assert sum(isinstance(event, StatusObservation) for event in retained) == 1

    async def test_summarization_excludes_status_content(self) -> None:
        agent = Agent("status", config=TestConfig("one", "two"), middleware=[progress])
        reply = await agent.ask("first user text")
        reply = await reply.ask("latest user text")
        summary = TrackingConfig(TestConfig("summary"))

        history = list(await reply.history.get_events())
        await SummarizeCompact(target=2, config=summary).compact(history, reply.context, None)

        [call] = summary.calls
        [request] = call.messages
        assert isinstance(request, ModelRequest)
        [part] = request.parts
        assert isinstance(part, TextInput)
        assert "first user text" in part.content
        assert "progress:" not in part.content

    @pytest.mark.parametrize(
        ("anchor", "tail", "removed"),
        [
            pytest.param(
                DurableReasoning("native anchor"),
                [
                    BuiltinToolCallEvent("web_search", id="hosted"),
                    BuiltinToolResultEvent(parent_id="hosted", result=ToolResult("found")),
                    ModelResponse(ModelMessage("previous answer")),
                ],
                (DurableReasoning, BuiltinToolCallEvent, BuiltinToolResultEvent),
                id="missing-reasoning-anchor",
            ),
            pytest.param(
                ProviderTurnState(),
                [
                    ModelResponse(tool_calls=ToolCallsEvent([ToolCallEvent("remote", id="call-1")])),
                    ToolResultsEvent([ToolResultEvent(parent_id="call-1", result=ToolResult("result"))]),
                ],
                (ProviderTurnState, ModelResponse, ToolResultsEvent),
                id="missing-turn-state",
            ),
        ],
    )
    async def test_projected_status_does_not_hide_missing_provider_state(
        self, anchor: BaseEvent, tail: list[BaseEvent], removed: tuple[type[BaseEvent], ...]
    ) -> None:
        stream = MemoryStream()
        history = [anchor, StatusObservation([TextInput("saved")], source="fixture"), *tail]
        await stream.history.replace(history)
        config = TrackingConfig(TestConfig("next answer"))
        # Adding the new input pushes only the anchor out of the window.
        assembler = Middleware(AssemblerMiddleware, policies=[SlidingWindowPolicy(max_events=len(history))])
        agent = Agent("status", config=config, middleware=[assembler])

        await agent.ask("next", stream=stream)

        [call] = config.calls
        assert call.input_texts == ("saved", "next")
        assert not any(isinstance(event, removed) for event in call.messages)
