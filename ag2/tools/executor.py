# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from collections.abc import AsyncGenerator, Callable, Iterable
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import replace
from typing import Any, cast

from fast_depends.library.serializer import SerializerProto

from ag2.annotations import Context
from ag2.context import _ToolScope
from ag2.events import (
    BuiltinToolCallEvent,
    ClientToolCallEvent,
    ClientToolHandoff,
    DataInput,
    ModelMessage,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolNotFoundEvent,
    ToolResult,
    ToolResultEvent,
    ToolResultsEvent,
    is_nested_tool_event,
)
from ag2.exceptions import HumanInputError, ToolExecutionError, ToolNotFoundError
from ag2.history import FINAL_TURN_SKIPPED_TOOL_RESULT
from ag2.middleware import BaseMiddleware
from ag2.stream import EventHandler

from ._outcome import NestedFinal
from .tool import Tool

_CUT_OFF_BY_OUTPUT_LIMIT = (
    "Tool call was cut off by the output token limit and was not executed. Call it again with complete arguments."
)


class ToolExecutor:
    def __init__(self, serializer: SerializerProto) -> None:
        self.__serializer = serializer

    def register(
        self,
        stack: "ExitStack | AsyncExitStack",
        context: "Context",
        *,
        tools: Iterable["Tool"] = (),
        known_tools: Iterable[str] = (),
        nested_targets: dict[str, tuple[object, ...]] | None = None,
        middleware: Iterable["BaseMiddleware"] = (),
    ) -> None:
        stack.callback(setattr, context, "_tool_scope", context._tool_scope)
        context._tool_scope = _ToolScope(nested_targets or {}, ContextVar("nested_input"))
        stack.callback(context._tool_scope.close)
        stack.enter_context(context.stream.where(ToolCallsEvent).sub_scope(EventHandler(self.execute_tools)))

        for tool in tools:
            tool.register(stack, context, middleware=middleware)

        # fallback subscriber to raise NotFound event
        stack.enter_context(
            context.stream.where(ToolCallEvent).sub_scope(
                EventHandler(_tool_not_found(known_tools, context._tool_scope))
            ),
        )

    async def execute_tools(self, event: ToolCallsEvent, context: Context) -> None:
        if is_nested_tool_event(event):
            raise ValueError("A model batch cannot dispatch nested operations")
        results: list[ToolErrorEvent | ToolResultEvent] = []
        client_calls: list[ClientToolCallEvent] = []

        calls = event.calls
        cut_off_last = bool(event.cut_off and calls)
        executable = calls[:-1] if cut_off_last else calls

        # Execute called tools in parallel
        tasks = [asyncio.ensure_future(_execute_call(context, call)) for call in executable]
        try:
            outcomes = list(await asyncio.gather(*tasks))
            if cut_off_last:
                outcomes.append(ToolErrorEvent.from_call(calls[-1], ToolExecutionError(_CUT_OFF_BY_OUTPUT_LIMIT)))
        except (HumanInputError, asyncio.CancelledError):
            # ``gather`` propagates the first failure but leaves the rest of the
            # batch running detached, so a sibling would carry on — side effects
            # included — after the caller has been told the turn failed. Stop
            # them and settle the batch before the exception leaves, which is
            # also what makes the history repair at the turn boundary
            # deterministic.
            #
            # Cancellation reaches a sibling's tool coroutine as an ordinary
            # ``CancelledError``, which is not an ``Exception``, so nothing
            # downstream turns it into a ``ToolErrorEvent``.
            #
            # A *sync* tool is the limit of this: it runs in a worker thread via
            # ``sync_to_thread``, and a thread cannot be cancelled. Its await
            # point goes away immediately, so nothing it returns is ever sent or
            # recorded — but a side effect already under way still lands, after
            # the caller has been told. Do not read the settling below as a
            # guarantee that every side effect was stopped; it guarantees that
            # none of them is still owed a result.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        for outcome in outcomes:
            match outcome:
                case ClientToolCallEvent() as ev:
                    client_calls.append(ev)

                case ToolErrorEvent() as ev:
                    results.append(ev)

                case ToolResultEvent(result=result) as ev:
                    if result.final:
                        if len(result.parts) != 1:
                            raise ValueError("ToolResult with final=True must have exactly one part")
                        part = result.parts[0]
                        if isinstance(part, TextInput):
                            content = part.content
                        elif isinstance(part, DataInput):
                            content = self.__serializer.encode(part.data).decode()
                        else:
                            raise ValueError(f"Unsupported part type: {type(part)}")

                        # Record the whole batch before its final reply, so a later
                        # turn replays every call with its result. Publishing the
                        # ToolResultsEvent would trigger another model call.
                        await context.stream.history.append(
                            ToolResultsEvent([_settle_for_final_turn(item) for item in outcomes]),
                            context,
                        )
                        await context.send(
                            ModelResponse(
                                message=ModelMessage(
                                    content,
                                    metadata=result.metadata,
                                ),
                                response_force=True,
                            )
                        )
                        return
                    else:
                        results.append(ev)

                case ev:
                    results.append(ev)

        if client_calls:
            # The normal tools in this batch already ran — record their results
            # in history before handing the client calls back, or the next
            # turn's replay finds assistant tool_calls with no results and the
            # provider rejects the request. Appended, not sent: publishing a
            # ToolResultsEvent would trigger another model call, and the turn
            # is not over until the client answers its own calls.
            if results:
                await context.stream.history.append(ToolResultsEvent(results), context)
            # Preserve provider fields from the model's calls while dispatching
            # the names and arguments that tool middleware actually approved.
            pending = {call.id: call for call in client_calls}
            await context.send(
                ClientToolHandoff(
                    tool_calls=ToolCallsEvent([
                        _client_call_for_response(call, pending[call.id]) for call in event.calls if call.id in pending
                    ]),
                    response_force=True,
                )
            )

        else:
            await context.send(ToolResultsEvent(results))


def _settle_for_final_turn(outcome: ToolErrorEvent | ToolResultEvent | ClientToolCallEvent) -> ToolResultEvent:
    # A final result ends the turn before client calls are handed to the client,
    # so nothing will ever answer them. Close them off here rather than leave the
    # replayed transcript with a call that has no result.
    if isinstance(outcome, ClientToolCallEvent):
        return ToolResultEvent(
            parent_id=outcome.id, name=outcome.name, result=ToolResult(FINAL_TURN_SKIPPED_TOOL_RESULT)
        )
    return outcome


def _client_call_for_response(call: ToolCallEvent, outcome: ClientToolCallEvent) -> ToolCallEvent:
    response_call = copy(call)
    response_call.name = outcome.name
    response_call.arguments = outcome.arguments
    # A mapper or middleware may already have decoded the original arguments.
    response_call._serialized_arguments = None
    return response_call


class _NestedDispatch:
    def __init__(self, context: Context, allowed: Iterable[Tool], group: asyncio.TaskGroup) -> None:
        scope = context._tool_scope
        if context.tool_call_id is None or not scope or scope.owner is not asyncio.current_task() or not scope.active:
            raise RuntimeError("Nested dispatch requires an active invoking tool")
        self._outer_call_id = context.tool_call_id
        self._context: Context | None = context
        grants = {tool._registration_key for tool in allowed}
        self._allowed = {name for name, keys in scope.targets.items() if not grants.isdisjoint(keys)}
        self._group = group
        self._running: set[asyncio.Task[ToolResultEvent]] = set()

    def close(self) -> None:
        self._context = None
        for task in self._running:
            if not task.cancelling():
                task.cancel()

    async def __call__(self, name: str, arguments: dict[str, Any]) -> ToolResultEvent:
        context = self._context
        if context is None:
            raise RuntimeError("Nested dispatch has closed")
        if (caller := asyncio.current_task()) and caller.cancelling():
            raise asyncio.CancelledError
        scope = context._tool_scope
        if not scope or not scope.active:
            raise RuntimeError("Nested dispatch has closed")
        if name not in self._allowed:
            raise ToolNotFoundError(name)
        if name not in scope.hosts:
            raise TypeError(f"No nested host handler for {name!r}")
        call = ToolCallEvent(name, arguments=json.dumps(arguments), outer_call_id=self._outer_call_id)
        task = self._group.create_task(self._run(context, scope, call))
        self._running.add(task)
        task.add_done_callback(self._running.discard)
        # The group owns execution. Waiting on the task directly would let a
        # cancelling caller interrupt cleanup a second time during group exit.
        try:
            await asyncio.wait((task,))
        except asyncio.CancelledError:
            if not task.cancelling():
                task.cancel()
            if scope.active:
                await asyncio.wait((task,))
            raise
        # Closing the dispatcher cancels unfinished work, not the invoking tool.
        if task.cancelled() and self._context is not None and scope.owner and scope.active:
            scope.owner.cancel()
        if task.cancelled() or task.exception() is not None:
            raise asyncio.CancelledError  # TaskGroup delivers terminal signals to the owner.
        return task.result()

    async def _run(self, context: Context, scope: _ToolScope, call: ToolCallEvent) -> ToolResultEvent:
        child = replace(context, tool_call_id=call.id, _nested_hitl=self._outer_call_id)
        token = scope.current_input.set(self._outer_call_id)
        try:
            # Register only the selected handler for this ID, after the run's
            # observers. They see the call even if execution is cancelled.
            handler = EventHandler(scope.hosts[call.name])
            with child.stream.where(ToolCallEvent.id == call.id).sub_scope(handler):
                outcome = await _execute_call(child, call)
            if isinstance(outcome, ClientToolCallEvent):
                raise TypeError("Nested calls cannot hand off to a client")
            if not isinstance(outcome, ToolErrorEvent) and outcome.result.final:
                raise NestedFinal(outcome.result)
            return outcome
        finally:
            scope.current_input.reset(token)


@asynccontextmanager
async def nested_dispatch(context: Context, *, allowed: Iterable[Tool]) -> AsyncGenerator[_NestedDispatch]:
    """Bind registered host handlers to one invocation. Only the outer call emits a batch."""
    try:
        async with asyncio.TaskGroup() as group:
            dispatch = _NestedDispatch(context, allowed, group)
            try:
                yield dispatch
            finally:
                dispatch.close()
    except BaseExceptionGroup as errors:
        # TaskGroup stops siblings and joins them. Preserve the normal AG2
        # channel failure and final-result signals at the invocation boundary.
        signal = errors.subgroup(HumanInputError) or errors.subgroup(NestedFinal)
        if signal is not None:
            error: BaseException = signal
            while isinstance(error, BaseExceptionGroup):
                error = error.exceptions[0]
            if isinstance(error, NestedFinal) and (owner := asyncio.current_task()) and owner.cancelling():
                raise asyncio.CancelledError from None
            raise error from None
        if len(errors.exceptions) == 1:
            raise errors.exceptions[0] from None
        raise


async def _execute_call(
    context: Context, call: ToolCallEvent
) -> ToolErrorEvent | ToolResultEvent | ClientToolCallEvent:
    async with context.stream.get(
        (ToolErrorEvent.parent_id == call.id)
        | (ToolResultEvent.parent_id == call.id)
        | (ClientToolCallEvent.id == call.id)
    ) as result:
        try:
            await context.send(call)
            # Standalone provider notifications need no reply, but each entry
            # in an executable batch must settle even if it has no local handler.
            if isinstance(call, BuiltinToolCallEvent) and not result.done():
                await context.send(ToolNotFoundEvent.from_call(call, ToolNotFoundError(call.name)))
            # A nested host call must settle during send. It cannot wait for
            # a client to resume the program after an intercepted call.
            if call.outer_call_id is not None and not result.done():
                raise TypeError(f"No host handler for nested tool {call.name!r}")
            # The condition above names the three types this can settle as;
            # `Stream.get` is typed for any event, since its filter is a runtime
            # object the checker cannot read.
            return cast("ToolErrorEvent | ToolResultEvent | ClientToolCallEvent", await result)

        # Same reasoning as in FunctionTool: a middleware that asked for human
        # input and got nowhere has not produced a tool failure, and an approval
        # that was never asked for must not read as one.
        except HumanInputError:
            raise

        except Exception as e:
            error = ToolErrorEvent.from_call(call, e)
            # A middleware exception can bypass the handler's publication.
            # Nested calls have no later batch to carry that failure.
            if call.outer_call_id is not None:
                if result.done():
                    return cast("ToolResultEvent", result.result())
                await context.send(error)
            return error


def _tool_not_found(known_tools: Iterable[str], scope: _ToolScope) -> Callable[..., Any]:
    async def _tool_not_found(event: "ToolCallEvent", context: "Context") -> None:
        # Another live session on the stream may have a different catalog.
        if event.outer_call_id is not None or (context._tool_scope and context._tool_scope.hosts is not scope.hosts):
            return
        if not isinstance(event, BuiltinToolCallEvent) and event.name not in known_tools:
            err = ToolNotFoundError(event.name)
            # Build via from_call so the event always carries a populated
            # ``result`` (the formatted error). Constructing it by hand is what
            # left ``result`` as ``None`` and crashed the provider mappers.
            await context.send(ToolNotFoundEvent.from_call(event, err))

    return _tool_not_found
