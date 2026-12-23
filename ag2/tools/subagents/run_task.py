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
from ag2.utils import (
    CONFIGURED_DEPENDENCIES_CONTEXT_KEY,
    RUN_HITL_CONTEXT_KEY,
    RUN_INVOCATION_CONTEXT_KEYS,
    RUN_MIDDLEWARE_CONTEXT_KEY,
    RUN_PLUGINS_CONTEXT_KEY,
)

from ._forwarding import PARENT_CANCELLED, DelegationRegistry, Forwarder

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
        if key == CONFIGURED_DEPENDENCIES_CONTEXT_KEY or key in RUN_INVOCATION_CONTEXT_KEYS:
            continue
        if key in configured and configured[key] is value:
            if key in worker_keys:
                continue
            inherited_configuration[key] = value
        inherited[key] = value
    inherited[CONFIGURED_DEPENDENCIES_CONTEXT_KEY] = inherited_configuration
    return inherited


def snapshot_run_invocation(parent: Mapping[Any, Any]) -> dict[Any, Any]:
    """Copy run-level ``ask(...)`` extras off a live parent context.

    Background delegations may start after the parent turn restores these keys,
    so callers that spawn later must snapshot while the parent turn is open.
    """
    return {
        RUN_MIDDLEWARE_CONTEXT_KEY: parent.get(RUN_MIDDLEWARE_CONTEXT_KEY, ()),
        RUN_PLUGINS_CONTEXT_KEY: parent.get(RUN_PLUGINS_CONTEXT_KEY, ()),
        RUN_HITL_CONTEXT_KEY: parent.get(RUN_HITL_CONTEXT_KEY),
    }


def _run_ask_kwargs(agent: "Agent[Any]", source: Mapping[Any, Any]) -> dict[str, Any]:
    """Kwargs that apply the parent's run extras to ``agent.ask``."""
    hitl_hook = source.get(RUN_HITL_CONTEXT_KEY)
    if agent._hitl_hook is not None:
        hitl_hook = None
    return {
        "middleware": source.get(RUN_MIDDLEWARE_CONTEXT_KEY) or (),
        "plugins": source.get(RUN_PLUGINS_CONTEXT_KEY) or (),
        "hitl_hook": hitl_hook,
    }


async def run_task(
    agent: "Agent[Any]",
    objective: str,
    *,
    parent_context: Context,
    context: str = "",
    stream: Stream | None = None,
    emit_events: bool = True,
    task_id: str | None = None,
    invocation: Mapping[Any, Any] | None = None,
) -> TaskResult:
    """Run a delegation on its own stream, forwarding all source events upward.

    ``emit_events`` suppresses only this delegation's lifecycle, never its usage.
    Source usage is delivered immediately; no subtask rollup is generated.
    ``invocation`` is a snapshot of the parent's run extras; when omitted they
    are read from ``parent_context`` (the parent turn must still be open).
    """
    task_id = task_id or uuid4().hex
    task_stream = stream or MemoryStream(history_source=parent_context.stream.history)
    prompt = f"{objective}\n\n## Context\n{context}" if context else objective
    forwarder = Forwarder(parent_context, task_id, agent.name, task_stream, objective, emit_events)
    registry = DelegationRegistry.for_context(parent_context)
    registry.register(forwarder)
    dependencies = _inherited_dependencies(parent_context.dependencies, agent.dependencies.keys())
    dependencies[Forwarder] = forwarder
    extras = _run_ask_kwargs(agent, invocation if invocation is not None else parent_context.dependencies)
    try:
        reply = await agent.ask(
            prompt,
            stream=task_stream,
            dependencies=dependencies,
            variables=derive_child_variables(parent_context.variables),
            middleware=extras["middleware"],
            plugins=extras["plugins"],
            hitl_hook=extras["hitl_hook"],
        )
    except asyncio.CancelledError as exc:
        await forwarder.reject(exc)
        origin = forwarder.origin
        reason = origin.reason if origin is not None and origin.halted else PARENT_CANCELLED
        usage = await forwarder.usage()
        task = asyncio.current_task()
        cancelling = getattr(task, "cancelling", None)
        if origin is None or not origin.halted or cancelling is not None and cancelling():
            raise
        return TaskResult(task_id, objective, None, False, task_stream, usage, RuntimeError(reason), cancelled=True)
    except Exception as exc:
        await forwarder.reject(exc)
        usage = await forwarder.usage()
        if isinstance(exc, HumanInputError):
            raise
        return TaskResult(task_id, objective, None, False, task_stream, usage, exc)
    else:
        usage = await forwarder.usage()
        return TaskResult(task_id, objective, reply.body, True, task_stream, usage)
    finally:
        forwarder.close()
        registry.unregister(task_id)
