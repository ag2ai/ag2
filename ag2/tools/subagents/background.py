# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterable
from typing import TYPE_CHECKING
from uuid import uuid4

from ag2.annotations import Context
from ag2.exceptions import HumanInputError
from ag2.middleware.base import ToolMiddleware
from ag2.stream import MemoryStream, Stream
from ag2.tools.final import tool

from .run_task import run_task
from .subagent_tool import StreamFactory, StreamOrFactory, SubagentTool, _resolve_stream_argument

if TYPE_CHECKING:
    from ag2.agent import Agent


def background_agent_tool(
    agent: "Agent",
    *,
    description: str,
    name: str | None = None,
    stream: StreamOrFactory | None = None,
    middleware: Iterable[ToolMiddleware] = (),
) -> SubagentTool:
    """Expose ``agent`` as a fire-and-forget background subagent tool.

    The returned tool starts the subagent and immediately returns a task id.
    The worker queues its outcome for the parent model's next call via
    ``context.enqueue``. If the parent turn has ended, the next ``ask``
    on the same stream picks up the queued message.

    ``stream=`` accepts the same shapes as ``subagent_tool``: ``None``, a
    ``Stream`` instance, or a ``StreamFactory``. A ``Stream`` instance is
    reused by every delegation, which makes the sub-agent stateful.
    """

    tool_name = name or f"background_task_{agent.name}"

    # Normalize `stream=` into a factory (or None) once, at construction time.
    stream_factory: StreamFactory | None = _resolve_stream_argument(stream)

    @tool(
        name=tool_name,
        description=description,
        middleware=middleware,
    )
    async def delegate(
        ctx: Context,
        objective: str,
        context: str = "",
    ) -> str:
        task_id = uuid4().hex
        task_stream = stream_factory(agent, ctx) if stream_factory else MemoryStream(history_source=ctx.stream.history)

        ctx.spawn_background(
            _run_and_deliver(
                agent,
                objective,
                context=context,
                parent_context=ctx,
                stream=task_stream,
                task_id=task_id,
            )
        )

        return f"Background task started: {task_id}"

    # Keep the target visible to capability discovery, like subagent_tool:
    # a background worker is still a subagent a client can invoke.
    background_tool = SubagentTool(agent, delegate)
    # The worker delivers directly to the model inbox, outside its caller's result.
    background_tool._supports_nested = False
    return background_tool


async def _run_and_deliver(
    agent: "Agent",
    objective: str,
    *,
    context: str,
    parent_context: Context,
    stream: Stream,
    task_id: str,
) -> None:
    try:
        result = await run_task(
            agent,
            objective,
            context=context,
            parent_context=parent_context,
            stream=stream,
            task_id=task_id,
        )
    except HumanInputError:
        # Unlike a foreground delegation, there's no caller to catch the error.
        # Keep private hook diagnostics on TaskFailed, out of the parent model's input.
        outcome = "failed:\nRequired human input was unavailable."
    else:
        outcome = f"completed:\n{result.result or ''}" if result.completed else f"failed:\n{result.error}"

    parent_context.enqueue(f"Background task {task_id} ({objective}) {outcome}")
