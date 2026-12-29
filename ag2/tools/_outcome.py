# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack, ExitStack
from copy import copy
from functools import partial

from ag2.annotations import Context
from ag2.events import ClientToolCallEvent, ToolCallEvent, ToolErrorEvent, ToolResult
from ag2.exceptions import HumanInputError
from ag2.middleware import ToolExecution, ToolMiddleware, ToolResultType
from ag2.stream import EventHandler


class NestedFinal(BaseException):  # noqa: N818 - control flow, not a tool failure
    """An inner final result ends the invoking tool, even across ``except Exception``."""

    def __init__(self, result: ToolResult) -> None:
        super().__init__()
        self.result = result


def register_host(
    stack: ExitStack | AsyncExitStack,
    context: Context,
    name: str,
    handler: Callable[[ToolCallEvent, Context], Awaitable[None]],
    *,
    nested: bool = True,
) -> None:
    """Direct calls route by name. A nested call belongs only to its invoking turn."""
    if nested and context._tool_scope is not None:
        context._tool_scope.hosts[name] = handler
    direct = (ToolCallEvent.name == name) & ToolCallEvent.outer_call_id.is_(None)
    stack.enter_context(context.stream.where(direct).sub_scope(EventHandler(handler)))


async def _continue_call(
    inner: ToolExecution, call: ToolCallEvent, event: ToolCallEvent, context: Context
) -> ToolResultType:
    # Middleware may construct a fresh event to replace arguments. Approvals
    # and downstream tools still belong to the registered invocation.
    if call.outer_call_id is not None:
        event = copy(event)
        event.id, event.name, event.outer_call_id, event.source = call.id, call.name, call.outer_call_id, call.source
    elif event.id != call.id:
        # A nested dispatch must link to the published call, not its replacement.
        event = copy(event)
        event.id = call.id
    return await inner(event, context)


async def _call_hook(
    hook: ToolMiddleware, inner: ToolExecution, call: ToolCallEvent, context: Context
) -> ToolResultType:
    event = call if call.outer_call_id is None else copy(call)
    return await hook(partial(_continue_call, inner, call), event, context)


def wrap_middleware(hook: ToolMiddleware, inner: ToolExecution) -> ToolExecution:
    return partial(_call_hook, hook, inner)


async def execute_and_publish(
    context: Context, call: ToolCallEvent, execution: ToolExecution, *, source: str | None = None
) -> None:
    if source is not None:
        event = call.handled_by(source)
    elif call.outer_call_id is not None:
        event = copy(call)
    else:
        # Direct Bash middleware edits the call that history will replay.
        event = call
    handler = context._tool_scope.error_handlers.get(call.name) if context._tool_scope else None
    try:
        outcome = await execution(event, context)
    except HumanInputError:
        raise
    except Exception as exc:
        if handler is None:
            raise
        outcome = handler(call, exc)
    else:
        if handler and isinstance(outcome, ToolErrorEvent):
            outcome = handler(call, outcome.error)
    if isinstance(outcome, ClientToolCallEvent):
        if call.outer_call_id is not None:
            raise TypeError("Nested calls cannot hand off to a client")
    elif outcome.parent_id != call.id or outcome.outer_call_id != call.outer_call_id:
        # A cache hit or short circuit need not have used from_call. Don't
        # mutate the cached value or let it settle a different invocation.
        outcome = copy(outcome)
        outcome.parent_id = call.id
        outcome.outer_call_id = call.outer_call_id
        if call.outer_call_id is not None:
            outcome.name = call.name
    await context.send(outcome)
