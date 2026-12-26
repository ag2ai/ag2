# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from dirty_equals import HasAttributes, IsInstance, IsStr

from ag2 import Agent, Context, TaskInject
from ag2.events import TaskCompleted, TaskStarted, ToolCallEvent
from ag2.events.task_events import TaskEvent
from ag2.task import Task, TaskSpec, TaskState
from ag2.testing import TestConfig


class Checkpoints:
    def __init__(self) -> None:
        self.states: dict[str, dict[str, object]] = {"prior": {"next_document": 12}}

    async def read(self, task_id: str) -> dict[str, object] | None:
        return self.states.get(task_id)

    async def write(self, task_id: str, state: dict[str, object]) -> None:
        self.states[task_id] = state


async def report_progress(task: TaskInject) -> str:
    """Report progress on the caller's task."""
    assert task is not None
    await task.progress({"from_tool": True})
    return "ok"


@pytest.mark.asyncio
async def test_direct_task_owns_the_agent_run_lifecycle(context: Context) -> None:
    agent = Agent("indexer", config=TestConfig(ToolCallEvent(name="report_progress"), "done"), tools=[report_progress])
    store = Checkpoints()
    spec = TaskSpec(
        title="index documents", description="resume indexing", payload={"region": "eu"}, capability="indexing"
    )
    task = Task(
        owner_id=agent.name,
        spec=spec,
        context=context,
        ttl_seconds=60,
        checkpoint_store=store,
        resume_from="prior",
    )

    async with task:
        assert task.resumed_state == {"next_document": 12}
        await agent.ask("index", stream=context.stream, dependencies=context.dependencies)
        await task.checkpoint({"next_document": 24})
        await task.complete({"indexed": 24})

    assert task.metadata.progress == {"from_tool": True}
    assert store.states[task.task_id] == {"next_document": 24}
    assert task.state == TaskState.COMPLETED
    events = await context.stream.history.get_events()
    assert [event for event in events if isinstance(event, TaskEvent)] == [
        IsInstance(TaskStarted)
        & HasAttributes(task_id=task.task_id, agent_name="indexer", spec=spec, expires_at=IsStr()),
        IsInstance(TaskCompleted) & HasAttributes(task_id=task.task_id, result={"indexed": 24}),
    ]
