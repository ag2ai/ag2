# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence

from ag2._replay import replayable_span
from ag2.annotations import Context
from ag2.events import BaseEvent, ModelRequest, ModelResponse
from ag2.middleware.base import BaseMiddleware, LLMCall, MiddlewareFactory
from ag2.middleware.describe import MiddlewareDescription


class HistoryLimiter(MiddlewareFactory):
    def __init__(self, max_events: int) -> None:
        if max_events < 1:
            raise ValueError("max_events must be greater than 0")
        self._max_events = max_events

    def describe(self) -> MiddlewareDescription:
        return MiddlewareDescription(
            kind=type(self).__qualname__,
            config={"max_events": self._max_events},
        )

    def __call__(self, event: "BaseEvent", context: "Context") -> "BaseMiddleware":
        return _HistoryLimiter(event, context, self._max_events)


class _HistoryLimiter(BaseMiddleware):
    """Truncate message history to a maximum number of events.

    ``max_events`` is a target, not a guarantee: split batches of results in
    the active tool round stay together, orphaned older events are dropped, and
    a tail that would reduce to nothing can widen instead (see :mod:`ag2._replay`).
    """

    def __init__(self, event: "BaseEvent", context: "Context", max_events: int) -> None:
        super().__init__(event, context)
        self._max_events = max_events

    async def on_llm_call(
        self,
        call_next: LLMCall,
        events: Sequence[BaseEvent],
        context: Context,
    ) -> ModelResponse:
        if len(events) <= self._max_events:
            return await call_next(events, context)

        first = events[0]
        if isinstance(first, ModelRequest):
            # Keep the first request separately so widening the tail cannot duplicate it.
            tail = events[1:]
            trimmed: Sequence[BaseEvent] = [
                first,
                *replayable_span(
                    tail,
                    len(events) - self._max_events,
                    allow_empty=self._max_events == 1,
                    keep_split_tool_round=True,
                ),
            ]
        else:
            trimmed = replayable_span(events, len(events) - self._max_events, keep_split_tool_round=True)

        return await call_next(trimmed, context)
