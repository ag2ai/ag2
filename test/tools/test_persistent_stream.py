# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest
from dirty_equals import IsList

from ag2 import Agent, Context, MemoryStream, tool
from ag2.events import ModelMessage, ModelResponse, TaskCompleted, TaskFailed, ToolCallEvent, ToolCallsEvent, Usage
from ag2.testing import Gate, TestConfig, TrackingConfig
from ag2.tools.subagents import persistent_stream
from ag2.tools.subagents.run_task import run_task
from ag2.usage import UsageReport
from test._helpers import release_and_check_serialized_turns


class TestPersistentStream:
    def test_reuses_worker_stream_on_parent_storage(self, context: Context) -> None:
        factory = persistent_stream()
        worker = Agent("helper", config=TestConfig("done"))

        first = factory(worker, context)
        second = factory(worker, context)

        assert isinstance(first, MemoryStream)
        assert first.history.storage is context.stream.history.storage
        assert first.id == second.id != context.stream.id

    def test_different_agents_get_different_streams(self, context: Context) -> None:
        factory = persistent_stream()
        alice = Agent("alice", config=TestConfig("done"))
        bob = Agent("bob", config=TestConfig("done"))

        assert factory(alice, context).id != factory(bob, context).id

    @pytest.mark.asyncio
    @pytest.mark.parametrize("share_dependencies", [True, False])
    async def test_history_follows_dependencies_not_storage(self, context: Context, share_dependencies: bool) -> None:
        config = TrackingConfig(TestConfig("done"))
        worker = Agent("helper", config=config)
        factory = persistent_stream()
        first = factory(worker, context)
        await worker.ask("first", stream=first)

        other = Context(
            stream=MemoryStream(history_source=context.stream.history),
            dependencies=context.dependencies.copy() if share_dependencies else {},
        )
        second = factory(worker, other)
        await worker.ask("second", stream=second)

        assert (first.id == second.id) is share_dependencies
        assert config.calls[-1].input_texts == (("first", "second") if share_dependencies else ("second",))


@pytest.mark.asyncio
class TestUsageAccountingOnAReusedStream:
    """The worker reports a running total; the parent counts each source call only once."""

    async def test_repeated_delegations_do_not_inflate_the_parent_total(self, context: Context) -> None:
        billed = Usage(prompt_tokens=100, completion_tokens=10, total_tokens=110)
        worker = Agent("worker", config=TestConfig(ModelResponse(ModelMessage("done"), usage=billed)))
        factory = persistent_stream()

        readings = [
            (await run_task(worker, "go", parent_context=context, stream=factory(worker, context))).usage
            for _ in range(3)
        ]

        spent = billed + billed + billed
        assert readings == [billed, billed + billed, spent]
        report = UsageReport.from_events(await context.stream.history.get_events())
        assert [record.usage for record in report.records] == [billed] * 3
        assert report.total == spent
        assert report.by_kind == {"model_call": spent}

    async def test_a_failed_delegation_on_a_reused_stream_reports_only_its_own_spend(self, context: Context) -> None:
        calls = 0

        @tool
        def flaky() -> str:
            """A downstream API that works once and then breaks."""
            nonlocal calls
            calls += 1
            if calls > 1:
                raise RuntimeError("downstream API is down")
            return "ok"

        dispatch = Usage(prompt_tokens=100, completion_tokens=10, total_tokens=110)
        wrapup = Usage(prompt_tokens=40, completion_tokens=4, total_tokens=44)
        worker = Agent(
            "worker",
            config=TestConfig(
                ModelResponse(tool_calls=ToolCallsEvent([ToolCallEvent("flaky")]), usage=dispatch),
                ModelResponse(ModelMessage("done"), usage=wrapup),
            ),
            tools=[flaky],
        )
        factory = persistent_stream()

        ok = await run_task(worker, "go", parent_context=context, stream=factory(worker, context))
        failed = await run_task(worker, "go again", parent_context=context, stream=factory(worker, context))

        assert ok.completed and not failed.completed
        assert isinstance(failed.error, RuntimeError)
        assert str(failed.error) == "downstream API is down"
        [completed] = await context.stream.history.where(TaskCompleted).all()
        [failure] = await context.stream.history.where(TaskFailed).all()
        assert completed.task_id == ok.task_id
        assert failure.task_id == failed.task_id != ok.task_id
        assert failed.usage == dispatch + wrapup + dispatch

        report = UsageReport.from_events(await context.stream.history.get_events())
        assert [record.usage for record in report.records] == [dispatch, wrapup, dispatch]
        assert report.total == dispatch + wrapup + dispatch
        assert report.by_kind == {"model_call": dispatch + wrapup + dispatch}


@pytest.mark.asyncio
class TestConcurrentDelegationsToOnePersistentWorker:
    async def test_concurrent_delegations_do_not_interleave(self, context: Context) -> None:
        gate = Gate()
        config = TrackingConfig(TestConfig(ToolCallEvent("pause"), "done"))
        worker = Agent("worker", config=config, tools=[gate.pause])
        factory = persistent_stream()

        async with asyncio.TaskGroup() as tasks:
            first = tasks.create_task(
                run_task(worker, "first", parent_context=context, stream=factory(worker, context))
            )
            await gate.wait_until_running()
            second = tasks.create_task(
                run_task(worker, "second", parent_context=context, stream=factory(worker, context))
            )
            await release_and_check_serialized_turns(gate, config, first, second)

        assert first.result().completed and second.result().completed

    async def test_concurrent_delegations_do_not_inflate_the_parent_total(self, context: Context) -> None:
        billed = Usage(prompt_tokens=100, completion_tokens=10, total_tokens=110)
        worker = Agent("worker", config=TestConfig(ModelResponse(ModelMessage("done"), usage=billed)))
        factory = persistent_stream()

        first, second = await asyncio.gather(
            run_task(worker, "first", parent_context=context, stream=factory(worker, context)),
            run_task(worker, "second", parent_context=context, stream=factory(worker, context)),
        )

        assert first.completed and second.completed
        spent = billed + billed
        report = UsageReport.from_events(await context.stream.history.get_events())
        assert report.total == spent
        assert report.by_kind == {"model_call": spent}
        # Whichever delegation went second sees the cumulative usage of both.
        assert [first.usage, second.usage] == IsList(billed, spent, check_order=False)
