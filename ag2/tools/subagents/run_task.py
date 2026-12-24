# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from ag2.annotations import Context
from ag2.events import Usage
from ag2.exceptions import HumanInputError
from ag2.scopes import derive_child_variables
from ag2.stream import MemoryStream, Stream
from ag2.task import TaskState
from ag2.utils import CONFIGURED_DEPENDENCIES_CONTEXT_KEY

from ._forwarding import DelegationRegistry, Forwarder

if TYPE_CHECKING:
    from ag2.agent import Agent


@dataclass
class TaskResult:
    task_id: str
    objective: str
    result: str | None
    completed: bool
    stream: Stream
    usage: Usage
    """Cumulative stream snapshot for inspection, never an additive record."""
    error: Exception | None = None
    cancelled: bool = False
    terminal_state: TaskState | None = None
    """The lifecycle may have adopted an external terminal before ask() settled."""
    terminal_adopted: bool = False


def _inherited_dependencies(parent: Mapping[Any, Any], worker_keys: Collection[Any]) -> dict[Any, Any]:
    """Select the parent's dependencies a worker receives as invocation dependencies.

    Values the caller supplied for the request (``ask(dependencies=...)`` or set
    at runtime) override the worker's own. The parent's configuration (its
    constructor dependencies and plugin defaults) only fills keys the worker
    does not configure itself, and stays marked as configuration downstream.
    """
    configured: Mapping[Any, Any] = parent.get(CONFIGURED_DEPENDENCIES_CONTEXT_KEY, {})
    inherited: dict[Any, Any] = {}
    inherited_configuration: dict[Any, Any] = {}
    for key, value in parent.items():
        if key == CONFIGURED_DEPENDENCIES_CONTEXT_KEY:
            continue
        if key in configured and configured[key] is value:
            if key in worker_keys:
                continue
            inherited_configuration[key] = value
        inherited[key] = value
    inherited[CONFIGURED_DEPENDENCIES_CONTEXT_KEY] = inherited_configuration
    return inherited


async def run_task(
    agent: "Agent[Any]",
    objective: str,
    *,
    parent_context: Context,
    context: str = "",
    stream: Stream | None = None,
    emit_events: bool = True,
    task_id: str | None = None,
) -> TaskResult:
    """Run a delegation on its own stream, forwarding all source events upward.

    ``emit_events`` suppresses only this delegation's lifecycle, never its usage.
    Source usage is delivered immediately; no subtask rollup is generated.
    """
    task_id = task_id or uuid4().hex
    task_stream = stream or MemoryStream(history_source=parent_context.stream.history)
    prompt = f"{objective}\n\n## Context\n{context}" if context else objective
    forwarder = Forwarder(parent_context, task_id, agent.name, task_stream, objective, emit_events)
    registry = DelegationRegistry.for_context(parent_context)
    registry.register(forwarder)
    dependencies = _inherited_dependencies(parent_context.dependencies, agent.dependencies.keys())
    dependencies[Forwarder] = forwarder
    try:
        reply = await agent.ask(
            prompt,
            stream=task_stream,
            dependencies=dependencies,
            variables=derive_child_variables(parent_context.variables),
        )
    except asyncio.CancelledError as exc:
        await forwarder.reject(exc)
        reason = forwarder.halt_reason
        usage = await forwarder.usage()
        task = asyncio.current_task()
        cancelling = getattr(task, "cancelling", None)
        if reason is None or cancelling is not None and cancelling():
            raise
        result = TaskResult(task_id, objective, None, False, task_stream, usage, RuntimeError(reason), cancelled=True)
    except Exception as exc:
        await forwarder.reject(exc)
        usage = await forwarder.usage()
        if isinstance(exc, HumanInputError):
            raise
        result = TaskResult(task_id, objective, None, False, task_stream, usage, exc)
    else:
        usage = await forwarder.usage()
        result = TaskResult(task_id, objective, reply.body, True, task_stream, usage)
    finally:
        forwarder.close()
        registry.unregister(task_id)
    if forwarder.task is not None:
        result.terminal_state = forwarder.task.state
        result.terminal_adopted = forwarder.task._terminal_adopted
    return result
