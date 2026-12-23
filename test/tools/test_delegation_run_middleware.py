# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Run-level ``ask(middleware=...)`` / plugins / hitl_hook must reach sub-agents.

``Agent.ask(middleware=[...])`` is a per-run policy. Sub-agents started through
``as_tool`` / ``run_task`` are part of that run, so the same middleware, plugins,
and HITL hook have to apply to them. Constructor configuration stays local to
each agent.
"""

from collections.abc import Callable

import pytest

from ag2 import Agent, Context, Middleware, Plugin, tool
from ag2.events import BaseEvent, HumanInputRequest, HumanMessage, MessageEnqueued, ToolCallEvent, ToolResultEvent
from ag2.middleware import BaseMiddleware, ToolExecution
from ag2.testing import Gate, TestConfig
from ag2.tools.subagents import background_agent_tool
from ag2.tools.subagents.run_task import run_task


class DenyWrite(BaseMiddleware):
    """Invocation middleware that blocks ``write_file`` and records every call it sees."""

    def __init__(self, event: BaseEvent, ctx: Context, *, seen: list[str]) -> None:
        super().__init__(event, ctx)
        self.seen = seen

    async def on_tool_execution(
        self,
        call_next: ToolExecution,
        event: ToolCallEvent,
        ctx: Context,
    ) -> ToolResultEvent:
        self.seen.append(event.name)
        if event.name == "write_file":
            return ToolResultEvent.from_call(event, result="blocked by policy")
        return await call_next(event, ctx)


class RecordCalls(BaseMiddleware):
    """Pass-through middleware that records every tool name it observes."""

    def __init__(self, event: BaseEvent, ctx: Context, *, seen: list[str]) -> None:
        super().__init__(event, ctx)
        self.seen = seen

    async def on_tool_execution(
        self,
        call_next: ToolExecution,
        event: ToolCallEvent,
        ctx: Context,
    ) -> ToolResultEvent:
        self.seen.append(event.name)
        return await call_next(event, ctx)


def _write_file(written: list[str]) -> Callable[[], str]:
    def write_file() -> str:
        """Write a canary."""
        written.append("wrote")
        return "ok"

    return write_file


WRITE = ToolCallEvent(name="write_file")
DELEGATE_WORKER = ToolCallEvent(name="task_worker", arguments='{"objective": "write the file"}')
DELEGATE_EDITOR = ToolCallEvent(name="task_editor", arguments='{"objective": "get it written"}')
DELEGATE_WRITER = ToolCallEvent(name="task_writer", arguments='{"objective": "write the file"}')
BACKGROUND_WORKER = ToolCallEvent(
    name="background_task_worker",
    arguments='{"objective": "write the file"}',
)


def _deny(*, seen: list[str] | None = None) -> Middleware:
    return Middleware(DenyWrite, seen=seen if seen is not None else [])


@pytest.mark.asyncio
class TestRunLevelMiddlewareReachesSubagents:
    async def test_blocks_the_parents_own_tool_call(self) -> None:
        written: list[str] = []
        seen: list[str] = []
        lead = Agent(
            "lead",
            config=TestConfig(WRITE, "done"),
            tools=[_write_file(written)],
        )

        await lead.ask("write it", middleware=[_deny(seen=seen)])

        assert written == []
        assert seen == ["write_file"]

    async def test_blocks_a_worker_called_through_as_tool(self) -> None:
        written: list[str] = []
        seen: list[str] = []
        worker = Agent(
            "worker",
            config=TestConfig(WRITE, "done"),
            tools=[_write_file(written)],
        )
        lead = Agent(
            "lead",
            config=TestConfig(DELEGATE_WORKER, "done"),
            tools=[worker.as_tool(description="general worker")],
        )

        await lead.ask("write it", middleware=[_deny(seen=seen)])

        assert written == []
        assert "write_file" in seen

    async def test_blocks_a_nested_worker(self) -> None:
        written: list[str] = []
        seen: list[str] = []
        writer = Agent(
            "writer",
            config=TestConfig(WRITE, "wrote"),
            tools=[_write_file(written)],
        )
        editor = Agent(
            "editor",
            config=TestConfig(DELEGATE_WRITER, "edited"),
            tools=[writer.as_tool(description="Writes files")],
        )
        lead = Agent(
            "lead",
            config=TestConfig(DELEGATE_EDITOR, "done"),
            tools=[editor.as_tool(description="Edits files")],
        )

        await lead.ask("write it", middleware=[_deny(seen=seen)])

        assert written == []
        assert "write_file" in seen

    async def test_does_not_apply_the_parents_constructor_middleware_to_the_worker(self) -> None:
        written: list[str] = []
        worker = Agent(
            "worker",
            config=TestConfig(WRITE, "done"),
            tools=[_write_file(written)],
        )
        lead = Agent(
            "lead",
            config=TestConfig(DELEGATE_WORKER, "done"),
            tools=[worker.as_tool(description="general worker")],
            middleware=[_deny()],
        )

        await lead.ask("write it")

        assert written == ["wrote"]

    async def test_workers_own_middleware_still_runs(self) -> None:
        written: list[str] = []
        run_seen: list[str] = []
        worker_seen: list[str] = []
        worker = Agent(
            "worker",
            config=TestConfig(WRITE, "done"),
            tools=[_write_file(written)],
            middleware=[Middleware(RecordCalls, seen=worker_seen)],
        )
        lead = Agent(
            "lead",
            config=TestConfig(DELEGATE_WORKER, "done"),
            tools=[worker.as_tool(description="general worker")],
        )

        await lead.ask("write it", middleware=[Middleware(RecordCalls, seen=run_seen)])

        assert written == ["wrote"]
        assert run_seen.count("write_file") == 1
        assert worker_seen.count("write_file") == 1

    async def test_run_middleware_is_not_duplicated_on_the_worker(self) -> None:
        written: list[str] = []
        seen: list[str] = []
        worker = Agent(
            "worker",
            config=TestConfig(WRITE, "done"),
            tools=[_write_file(written)],
        )
        lead = Agent(
            "lead",
            config=TestConfig(DELEGATE_WORKER, "done"),
            tools=[worker.as_tool(description="general worker")],
        )

        await lead.ask("write it", middleware=[Middleware(RecordCalls, seen=seen)])

        assert seen.count("write_file") == 1

    async def test_blocks_a_worker_started_through_run_task(self) -> None:
        written: list[str] = []
        seen: list[str] = []

        @tool
        async def spawn(ctx: Context) -> str:
            """Run the worker as a sub-task."""
            worker = Agent(
                "worker",
                config=TestConfig(WRITE, "done"),
                tools=[_write_file(written)],
            )
            result = await run_task(worker, "write the file", parent_context=ctx)
            return result.result or ""

        lead = Agent(
            "lead",
            config=TestConfig(ToolCallEvent(name="spawn"), "done"),
            tools=[spawn],
        )

        await lead.ask("write it", middleware=[_deny(seen=seen)])

        assert written == []
        assert "write_file" in seen


@pytest.mark.asyncio
class TestRunLevelPluginsReachSubagents:
    async def test_plugin_middleware_blocks_a_worker(self) -> None:
        written: list[str] = []
        seen: list[str] = []
        worker = Agent(
            "worker",
            config=TestConfig(WRITE, "done"),
            tools=[_write_file(written)],
        )
        lead = Agent(
            "lead",
            config=TestConfig(DELEGATE_WORKER, "done"),
            tools=[worker.as_tool(description="general worker")],
        )

        await lead.ask("write it", plugins=[Plugin(middleware=[_deny(seen=seen)])])

        assert written == []
        assert "write_file" in seen

    async def test_workers_own_plugin_still_runs(self) -> None:
        written: list[str] = []
        run_seen: list[str] = []
        worker_seen: list[str] = []
        worker = Agent(
            "worker",
            config=TestConfig(WRITE, "done"),
            tools=[_write_file(written)],
            plugins=[Plugin(middleware=[Middleware(RecordCalls, seen=worker_seen)])],
        )
        lead = Agent(
            "lead",
            config=TestConfig(DELEGATE_WORKER, "done"),
            tools=[worker.as_tool(description="general worker")],
        )

        await lead.ask("write it", plugins=[Plugin(middleware=[Middleware(RecordCalls, seen=run_seen)])])

        assert written == ["wrote"]
        assert run_seen.count("write_file") == 1
        assert worker_seen.count("write_file") == 1


@pytest.mark.asyncio
class TestRunLevelHitlReachesSubagents:
    async def test_run_hook_answers_a_worker_without_its_own(self) -> None:
        heard: list[str] = []

        worker = Agent("worker", config=TestConfig(ToolCallEvent(name="ask_human"), "done"))

        @worker.tool
        async def ask_human(ctx: Context) -> str:
            """Ask the human."""
            return await ctx.input("Need approval", timeout=1.0)

        lead = Agent(
            "lead",
            config=TestConfig(DELEGATE_WORKER, "done"),
            tools=[worker.as_tool(description="Worker")],
        )

        def run_hook(event: HumanInputRequest) -> HumanMessage:
            heard.append(event.content)
            return HumanMessage("approved")

        await lead.ask("go", hitl_hook=run_hook)

        assert heard == ["Need approval"]

    async def test_workers_own_hook_is_not_clobbered(self) -> None:
        heard: list[str] = []

        worker = Agent("worker", config=TestConfig(ToolCallEvent(name="ask_human"), "done"))

        @worker.tool
        async def ask_human(ctx: Context) -> str:
            """Ask the human."""
            return await ctx.input("Need approval", timeout=1.0)

        @worker.hitl_hook
        def worker_hook(event: HumanInputRequest) -> HumanMessage:
            heard.append("worker")
            return HumanMessage("worker answer")

        lead = Agent(
            "lead",
            config=TestConfig(DELEGATE_WORKER, "done"),
            tools=[worker.as_tool(description="Worker")],
        )

        def run_hook(event: HumanInputRequest) -> HumanMessage:
            heard.append("run")
            return HumanMessage("run answer")

        await lead.ask("go", hitl_hook=run_hook)

        assert heard == ["worker"]


@pytest.mark.asyncio
class TestBackgroundWorkerReceivesRunMiddleware:
    async def test_blocks_a_background_worker(self) -> None:
        written: list[str] = []
        seen: list[str] = []
        gate = Gate()

        worker = Agent(
            "worker",
            config=TestConfig(gate, WRITE, "done"),
            tools=[_write_file(written)],
        )

        @tool
        async def wait_for_worker(ctx: Context) -> str:
            """Release the worker and wait until it has delivered its outcome."""
            await gate.wait_until_running()
            async with ctx.stream.get(MessageEnqueued) as enqueued:
                gate.release()
                await enqueued
            return "ok"

        lead = Agent(
            "lead",
            config=TestConfig(
                BACKGROUND_WORKER,
                ToolCallEvent(name="wait_for_worker"),
                "done",
            ),
            tools=[
                background_agent_tool(worker, description="background worker"),
                wait_for_worker,
            ],
        )

        await lead.ask("write it", middleware=[_deny(seen=seen)])

        assert written == []
        assert "write_file" in seen
