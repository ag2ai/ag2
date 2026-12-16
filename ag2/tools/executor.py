# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from collections.abc import Callable, Generator, Iterable
from contextlib import AsyncExitStack, ExitStack, contextmanager
from copy import copy
from typing import Any, cast

from fast_depends.library.serializer import SerializerProto

from ag2.annotations import Context
from ag2.events import (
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
)
from ag2.exceptions import HumanInputError, ToolNotFoundError
from ag2.history import FINAL_TURN_SKIPPED_TOOL_RESULT
from ag2.middleware import BaseMiddleware
from ag2.stream import EventHandler

from .tool import Tool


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
        middleware: Iterable["BaseMiddleware"] = (),
    ) -> None:
        stack.enter_context(context.stream.where(ToolCallsEvent).sub_scope(EventHandler(self.execute_tools)))

        for tool in tools:
            tool.register(stack, context, middleware=middleware)

        # fallback subscriber to raise NotFound event
        stack.enter_context(
            context.stream.where(ToolCallEvent).sub_scope(EventHandler(_tool_not_found(known_tools))),
        )

    async def execute_tools(self, event: ToolCallsEvent, context: Context) -> None:
        results: list[ToolErrorEvent | ToolResultEvent] = []
        client_calls: list[ClientToolCallEvent] = []

        # Execute called tools in parallel
        tasks = [asyncio.ensure_future(_execute_call(context, call)) for call in event.calls]
        try:
            outcomes = await asyncio.gather(*tasks)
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
    def __init__(self, context: Context, allowed: Iterable[str]) -> None:
        if context.tool_call_id is None:
            raise RuntimeError("Nested dispatch requires an invoking tool")
        self._outer_call_id = context.tool_call_id
        self._context: Context | None = context
        self._allowed = frozenset(allowed)

    def close(self) -> None:
        self._context = None

    async def __call__(self, name: str, arguments: dict[str, Any]) -> ToolResultEvent:
        if self._context is None:
            raise RuntimeError("Nested dispatch has closed")
        if name not in self._allowed:
            raise ToolNotFoundError(name)
        call = ToolCallEvent(name, arguments=json.dumps(arguments), outer_call_id=self._outer_call_id)
        outcome = await _execute_call(self._context, call)
        if isinstance(outcome, ClientToolCallEvent):
            raise TypeError("Nested calls cannot hand off to a client")
        return outcome


@contextmanager
def nested_dispatch(context: Context, *, allowed: Iterable[str]) -> Generator[_NestedDispatch]:
    """Bind a host callback to one outer tool and its permitted names for this turn.

    Dispatch single calls through the live subscribers. Only the outer executor
    publishes the batch that advances the model loop.
    """
    dispatch = _NestedDispatch(context, allowed)
    try:
        yield dispatch
    finally:
        dispatch.close()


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
            # send awaits registered handlers. A provider-only schema can be
            # known to the turn without any host handler to settle this call.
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
            if call.outer_call_id is not None and not result.done():
                await context.send(error)
            return error


def _tool_not_found(known_tools: Iterable[str]) -> Callable[..., Any]:
    async def _tool_not_found(event: "ToolCallEvent", context: "Context") -> None:
        if event.name not in known_tools:
            err = ToolNotFoundError(event.name)
            # Build via from_call so the event always carries a populated
            # ``result`` (the formatted error). Constructing it by hand is what
            # left ``result`` as ``None`` and crashed the provider mappers.
            await context.send(ToolNotFoundEvent.from_call(event, err))

    return _tool_not_found
