# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Coroutine, Generator
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager, contextmanager
from copy import copy
from dataclasses import dataclass
from functools import partial
from typing import Any, overload
from uuid import uuid4

from fast_depends.core import CallModel

from ag2.types import ClassInfo, RequestOrigin, SendableMessage

from .annotations import Context as AnnotatedContext
from .context import ConversationContext, Stream, StreamId, SubId, _EventT, drop_background_task
from .events import (
    BaseEvent,
    HumanInputRequest,
    HumanMessage,
    Input,
    ModelRequest,
    ToolApprovalRequest,
    ToolCallEvent,
    ToolResultEvent,
    is_nested_tool_event,
)
from .events.conditions import Condition, TypeCondition
from .events.delegation import delivery_of
from .history import History, HistoryDecoder, MemoryStorage, Storage
from .utils import CONTEXT_OPTION_NAME, _validate_timeout, build_model

__all__ = ("MemoryStream", "Stream")


@dataclass(slots=True)
class _Subscription:
    condition: Condition | None
    run: Callable[[BaseEvent, ConversationContext], Awaitable[Any]]
    timeout: float | None

    async def __call__(self, event: BaseEvent, context: ConversationContext) -> Any:
        if self.timeout is None:
            return await self.run(event, context)
        return await asyncio.wait_for(self.run(event, context), timeout=self.timeout)


@dataclass(slots=True)
class _InjectedCall:
    """Run a subscriber through dependency injection."""

    model: CallModel

    async def __call__(self, event: BaseEvent, context: ConversationContext) -> Any:
        # `asolve` annotates each positional as a tuple and each keyword as a dict; the values are arbitrary.
        args: tuple[Any, ...] = (event,)
        options: dict[str, Any] = {CONTEXT_OPTION_NAME: context}
        async with AsyncExitStack() as stack:
            return await self.model.asolve(
                *args,
                cache_dependencies={},
                stack=stack,
                dependency_provider=context.dependency_provider,
                **options,
            )


class EventHandler:
    """A framework handler called as ``func(event, context)``, without dependency injection.

    Internal: agent-loop handlers (tool dispatch, model call, HITL bridge, …) are
    closures recreated every turn, and their arguments are the event and the
    context — nothing to resolve or validate. Building a fast_depends model for
    each of them every turn is pure overhead, so ``MemoryStream`` calls these
    directly. User subscribers keep going through dependency injection.

    Another ``Stream`` implementation that does not know this type still works:
    the instance is an ordinary ``(event, context)`` callable.
    """

    __slots__ = ("func",)

    def __init__(self, func: Callable[[Any, ConversationContext], Awaitable[Any]]) -> None:
        self.func = func

    async def __call__(self, event: BaseEvent, context: AnnotatedContext) -> Any:
        return await self.func(event, context)


class ABCStream(Stream):
    @contextmanager
    def sub_scope(
        self,
        func: Callable[..., Any],
        *,
        interrupt: bool = False,
        sync_to_thread: bool = True,
        timeout: float | None = None,
    ) -> Generator[None]:
        sub_id = self.subscribe(
            func,
            interrupt=interrupt,
            sync_to_thread=sync_to_thread,
            timeout=timeout,
        )

        try:
            yield
        finally:
            self.unsubscribe(sub_id)

    @contextmanager
    def join(self, *, max_events: int | None = None) -> Generator[AsyncIterator[BaseEvent]]:
        queue = asyncio.Queue[BaseEvent]()

        async def write_events(event: BaseEvent) -> None:
            await queue.put(event)

        if max_events:

            async def listen_events() -> AsyncIterator[BaseEvent]:
                for _ in range(max_events):
                    yield await queue.get()

        else:

            async def listen_events() -> AsyncIterator[BaseEvent]:
                while True:
                    yield await queue.get()

        with self.sub_scope(write_events):
            yield listen_events()

    def where(
        self,
        condition: ClassInfo | Condition,
    ) -> "Stream":
        if not isinstance(condition, Condition):
            condition = TypeCondition(condition)
        return SubStream(self, condition)

    @overload
    def get(
        self,
        condition: type[_EventT],
    ) -> AbstractAsyncContextManager[asyncio.Future[_EventT]]: ...

    @overload
    def get(
        self,
        condition: ClassInfo | Condition,
    ) -> AbstractAsyncContextManager[asyncio.Future[BaseEvent]]: ...

    @asynccontextmanager
    async def get(
        self,
        condition: ClassInfo | Condition,
    ) -> AsyncGenerator[asyncio.Future[Any]]:
        # Typed per overload: a class condition yields only instances of it.
        result = asyncio.Future[Any]()

        async def wait_result(event: BaseEvent, context: ConversationContext) -> None:
            if not result.done():
                result.set_result(event)

        with self.where(condition).sub_scope(EventHandler(wait_result)):
            yield result


class _FilteredStorage:
    """Wraps a Storage backend, skipping events marked ``__transient__``."""

    __slots__ = ("_inner",)

    def __init__(self, inner: Storage) -> None:
        self._inner = inner

    async def save_event(self, event: BaseEvent, context: AnnotatedContext) -> None:
        if not getattr(type(event), "__transient__", False):
            await self._inner.save_event(event, context)


class MemoryStream(ABCStream):
    __slots__ = (
        "id",
        "_subscribers",
        "_interrupters",
        "history",
        "pending_messages",
        "_background_tasks",
        # Lazy asyncio.Lock used by Agent._execute to serialize concurrent
        # turns on this stream. Shared with every other object carrying the
        # same `id`; cached here so the lookup is one attribute read. See
        # agent.py's `_get_stream_turn_lock`. Declared here so __slots__
        # doesn't reject the assignment.
        "_ag2_turn_lock",
    )

    # Writable here; the `Stream` protocol only promises they can be read.
    history: History
    pending_messages: list[ModelRequest]

    def __init__(
        self,
        storage: Storage | None = None,
        *,
        id: StreamId | None = None,
        persist_all: bool = False,
        history_source: History | None = None,
        decode_history: HistoryDecoder | None = None,
    ) -> None:
        """Configure storage and its decoder, or inherit both from ``history_source``."""
        if history_source is not None:
            if storage is not None or decode_history is not None:
                raise ValueError("history_source cannot be combined with storage or decode_history")
            storage = history_source.storage
            decode_history = history_source._decode_history
        self.id: StreamId = id or uuid4()

        self._subscribers: dict[SubId, _Subscription] = {}
        # ordered dict
        self._interrupters: dict[SubId, _Subscription] = {}

        storage = storage if storage is not None else MemoryStorage()
        self.history = History(self.id, storage, decode_history=decode_history)

        # Stream-scoped inbox + background task set. The inbox outlives any
        # single ``ask`` so a background task that finishes after ``ask``
        # returns still delivers — the next ``ask`` on this stream merges
        # the leftover into its initial request.
        self.pending_messages = []
        self._background_tasks: set[asyncio.Task[None]] = set()

        # Agent._execute populates this lazily on first turn — setting it
        # to None here so `getattr(..., None)` returns None instead of
        # hitting a slot-uninitialized AttributeError.
        self._ag2_turn_lock = None

        if persist_all:
            # Persist every event including transient ones (streaming chunks, lifecycle, etc.)
            self.subscribe(storage.save_event)
        else:
            # Default: skip events marked __transient__ (ModelMessageChunk, TaskProgress, etc.)
            # These are real-time streaming artifacts superseded by their final counterparts.
            self.subscribe(EventHandler(_FilteredStorage(storage).save_event))

    def enqueue(self, *content: "SendableMessage | Input", origin: RequestOrigin = "service") -> None:
        if not content:
            return
        parts = [Input.ensure_input(item) for item in content]
        self.pending_messages.append(ModelRequest(parts, origin=origin))

    def spawn_background(self, coro: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(partial(drop_background_task, self._background_tasks))
        return task

    @overload
    def subscribe(
        self,
        func: Callable[..., Any],
        *,
        interrupt: bool = False,
        sync_to_thread: bool = True,
        timeout: float | None = None,
        condition: Condition | None = None,
    ) -> SubId: ...

    @overload
    def subscribe(
        self,
        func: None = None,
        *,
        interrupt: bool = False,
        sync_to_thread: bool = True,
        timeout: float | None = None,
        condition: Condition | None = None,
    ) -> Callable[[Callable[..., Any]], SubId]: ...

    def subscribe(
        self,
        func: Callable[..., Any] | None = None,
        *,
        interrupt: bool = False,
        sync_to_thread: bool = True,
        timeout: float | None = None,
        condition: Condition | None = None,
    ) -> Callable[[Callable[..., Any]], SubId] | SubId:
        """Subscribe with an optional finite positive per-call timeout in seconds.

        ``None`` waits indefinitely. The limit covers dependency resolution,
        handler execution, and dependency cleanup. Expiry raises ``TimeoutError``
        to ``send`` and stops delivery of that event to subsequent handlers.
        Cancellation is cooperative; worker threads can continue after expiry.
        """
        _validate_timeout(timeout)

        def sub(s: Callable[..., Any]) -> SubId:
            sub_id = uuid4()
            run: Callable[[BaseEvent, ConversationContext], Awaitable[Any]]
            if isinstance(s, EventHandler):
                run = s.func
            else:
                run = _InjectedCall(build_model(s, sync_to_thread=sync_to_thread, serialize_result=False))
            subscription = _Subscription(condition, run, timeout)
            if interrupt:
                self._interrupters[sub_id] = subscription
            else:
                self._subscribers[sub_id] = subscription
            return sub_id

        if func:
            return sub(func)
        return sub

    def unsubscribe(self, sub_id: SubId) -> None:
        self._subscribers.pop(sub_id, None)
        self._interrupters.pop(sub_id, None)

    async def send(self, event: BaseEvent, context: "ConversationContext") -> None:
        delivery = delivery_of(event)
        validate = delivery.validate if delivery is not None else None
        # An authorized host call can be edited, but never rerouted or turned
        # into a conversational event. Keep the sender's correlation intact.
        nested = is_nested_tool_event(event)
        # interrupters should follow registration order
        for interrupter in tuple(self._interrupters.values()):
            if validate is not None:
                validate()
            if interrupter.condition and not interrupter.condition(event):
                continue

            if not (e := await interrupter(copy(event) if nested else event, context)):
                return
            if nested and not _same_route(event, e):
                raise ValueError("Cannot redirect a nested tool event")
            event = e

        # TODO: we need to publish under RWLock to prevent
        # subscribers dictionary mutation. Now it is protected by copy
        for subscriber in tuple(self._subscribers.values()):
            if validate is not None:
                validate()
            if subscriber.condition and not subscriber.condition(event):
                continue

            await subscriber(copy(event) if nested else event, context)


def _same_route(original: BaseEvent, replacement: BaseEvent) -> bool:
    if type(replacement) is not type(original) or getattr(replacement, "outer_call_id", None) != getattr(
        original, "outer_call_id", None
    ):
        return False
    if isinstance(original, HumanInputRequest) and isinstance(replacement, HumanInputRequest):
        if original.id != replacement.id or original.task_id != replacement.task_id:
            return False
        if isinstance(original, ToolApprovalRequest) and isinstance(replacement, ToolApprovalRequest):
            return original.tool_call_id == replacement.tool_call_id
    if isinstance(original, HumanMessage) and isinstance(replacement, HumanMessage):
        return original.parent_id == replacement.parent_id
    if isinstance(original, ToolCallEvent) and isinstance(replacement, ToolCallEvent):
        return (original.name, original.id) == (replacement.name, replacement.id)
    if isinstance(original, ToolResultEvent) and isinstance(replacement, ToolResultEvent):
        return (original.name, original.parent_id) == (replacement.name, replacement.parent_id)
    return True


class SubStream(ABCStream):
    __slots__ = (
        "id",
        "_filter_condition",
        "_parent",
    )

    def __init__(
        self,
        parent: Stream,
        condition: Condition,
    ) -> None:
        # A subscription filter shares its parent's conversation. History storage
        # and agent turn locks must therefore use the same stream identity.
        self.id: StreamId = parent.id

        self._filter_condition = condition
        self._parent = parent

    @overload
    def subscribe(
        self,
        func: Callable[..., Any],
        *,
        interrupt: bool = False,
        sync_to_thread: bool = True,
        timeout: float | None = None,
        condition: Condition | None = None,
    ) -> SubId: ...

    @overload
    def subscribe(
        self,
        func: None = None,
        *,
        interrupt: bool = False,
        sync_to_thread: bool = True,
        timeout: float | None = None,
        condition: Condition | None = None,
    ) -> Callable[[Callable[..., Any]], SubId]: ...

    def subscribe(
        self,
        func: Callable[..., Any] | None = None,
        *,
        interrupt: bool = False,
        sync_to_thread: bool = True,
        timeout: float | None = None,
        condition: Condition | None = None,
    ) -> Callable[[Callable[..., Any]], SubId] | SubId:
        def sub(s: Callable[..., Any]) -> SubId:
            c = self._filter_condition
            if condition:
                c = c & condition

            return self._parent.subscribe(
                s,
                condition=c,
                interrupt=interrupt,
                sync_to_thread=sync_to_thread,
                timeout=timeout,
            )

        if func:
            return sub(func)
        return sub

    def unsubscribe(self, sub_id: SubId) -> None:
        return self._parent.unsubscribe(sub_id)

    async def send(self, event: BaseEvent, context: "ConversationContext") -> None:
        await self._parent.send(event, context)

    @property
    def history(self) -> History:
        return self._parent.history

    @property
    def pending_messages(self) -> list[ModelRequest]:
        return self._parent.pending_messages

    def enqueue(self, *content: "SendableMessage | Input", origin: RequestOrigin = "service") -> None:
        self._parent.enqueue(*content, origin=origin)

    def spawn_background(self, coro: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        return self._parent.spawn_background(coro)
